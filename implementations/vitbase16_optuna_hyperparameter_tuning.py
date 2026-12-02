import os
import sys
import gc
import logging
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
import timm
import optuna
from optuna.trial import TrialState

# =====================================================================
# GLOBAL CONFIGURATION
# =====================================================================
CLEAN_DATASET_PATH = 'dataset/clean_qr_codes.pickle'
LABELS_PATH = 'dataset/labels.pickle'
OUTPUT_DIR = 'fine-tuning/vitbase16_tuning'
LOG_FILENAME = 'vitbase16_optuna_tuning.log'

N_TRIALS = 100
MAX_EPOCHS = 20
PATIENCE = 4
MAX_GRAD_NORM = 1.0
SEED = 42
NUM_WORKERS = min(os.cpu_count() or 4, 8)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True
    # Enable TensorFloat-32 (TF32) on RTX 4070 Ti (Ada Lovelace) for faster ViT matrix multiplications
    torch.set_float32_matmul_precision('high')


class DualLogger:
    def __init__(self, stream, file_obj):
        self.stream = stream
        self.file_obj = file_obj

    def write(self, message):
        self.stream.write(message)
        self.file_obj.write(message)
        self.file_obj.flush()

    def flush(self):
        self.stream.flush()
        self.file_obj.flush()


class QRDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.resize = T.Resize((224, 224), interpolation=T.InterpolationMode.NEAREST)
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = torch.as_tensor(self.X[idx], dtype=torch.float32).view(1, 69, 69)
        img = img.repeat(3, 1, 1)
        img = self.normalize(self.resize(img))
        label = torch.as_tensor(self.y[idx], dtype=torch.float32)
        return img, label


def load_clean_data():
    with open(CLEAN_DATASET_PATH, 'rb') as f:
        X_clean = np.asarray(pickle.load(f))
    with open(LABELS_PATH, 'rb') as f:
        y = np.asarray(pickle.load(f)).astype(int)
    return X_clean, y


def build_model(drop_rate: float, drop_path_rate: float):
    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained=True,
        num_classes=1,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate
    )
    return model.to(device)


def evaluate_val_loss(model, val_loader, criterion):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits = model(X_batch).squeeze(1)
                loss = criterion(logits, y_batch)
            total_loss += loss.item() * len(y_batch)
    return total_loss / len(val_loader.dataset)


def objective(trial: optuna.Trial, train_dataset: Dataset, val_dataset: Dataset) -> float:
    lr = trial.suggest_float("lr", 1e-6, 1e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-3, 0.3, log=True)
    drop_rate = trial.suggest_float("dropout_rate", 0.0, 0.4, step=0.1)
    drop_path_rate = trial.suggest_float("drop_path_rate", 0.0, 0.3, step=0.1)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0)
    )

    model = build_model(drop_rate=drop_rate, drop_path_rate=drop_path_rate)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-7)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    epochs_no_improve = 0

    try:
        for epoch in range(MAX_EPOCHS):
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda'):
                    logits = model(X_batch).squeeze(1)
                    loss = criterion(logits, y_batch)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()

            val_loss = evaluate_val_loss(model, val_loader, criterion)
            scheduler.step()

            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= PATIENCE:
                break

        return best_val_loss

    except torch.cuda.OutOfMemoryError:
        print(f"[!] CUDA OutOfMemoryError on Trial {trial.number} (batch_size={batch_size}). Pruning trial...")
        raise optuna.exceptions.TrialPruned()

    finally:
        del model, optimizer, scheduler, criterion, scaler, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("[*] Loading clean dataset and preparing stratified validation split...")
    X_clean, y = load_clean_data()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    train_idx, _ = next(skf.split(X_clean, y))

    train_sub_idx, val_idx = train_test_split(
        train_idx, test_size=0.15, random_state=SEED, stratify=y[train_idx]
    )

    train_dataset = QRDataset(X_clean[train_sub_idx], y[train_sub_idx])
    val_dataset = QRDataset(X_clean[val_idx], y[val_idx])

    sampler = optuna.samplers.TPESampler(n_startup_trials=20, seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=5)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    print(f"[*] Starting ViT-Base/16 Automated Hyperparameter Search ({N_TRIALS} trials)...")
    study.optimize(lambda trial: objective(trial, train_dataset, val_dataset), n_trials=N_TRIALS)

    pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

    print("\n==========================================")
    print("VIT-BASE/16 HYPERPARAMETER SEARCH COMPLETE")
    print("==========================================")
    print(f"Total trials:    {len(study.trials)}")
    print(f"Pruned trials:   {len(pruned_trials)}")
    print(f"Complete trials: {len(complete_trials)}")

    best_trial = study.best_trial
    print(f"\nBest Validation Loss: {best_trial.value:.4f}")
    print("Optimal Hyperparameters to copy into your K-Fold script:")
    for key, value in best_trial.params.items():
        print(f"    {key.upper()}: {value}")

    df = study.trials_dataframe()
    csv_path = os.path.join(OUTPUT_DIR, "optuna_vitbase16_tuning_trials.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[*] Full tuning history saved to {csv_path}")

    # Generate interactive visualization HTML files for thesis defense
    try:
        import optuna.visualization as vis
        vis.plot_optimization_history(study).write_html(os.path.join(OUTPUT_DIR, "optimization_history.html"))
        vis.plot_param_importances(study).write_html(os.path.join(OUTPUT_DIR, "param_importance.html"))
        vis.plot_parallel_coordinate(study).write_html(os.path.join(OUTPUT_DIR, "parallel_coordinate.html"))
        print(f"[*] Interactive Optuna visualizations saved to {OUTPUT_DIR}/")
    except ImportError:
        print("[!] Plotly not installed. Skipping HTML visualization generation.")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log_path = os.path.join(OUTPUT_DIR, LOG_FILENAME)

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    with open(log_path, "w", encoding="utf-8") as log_file:
        sys.stdout = DualLogger(orig_stdout, log_file)
        sys.stderr = DualLogger(orig_stderr, log_file)

        # Rebind Optuna's internal logger to the wrapped DualLogger stream
        optuna.logging.disable_default_handler()
        optuna.logging.enable_propagation()
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(logging.Formatter("[%(levelname)s %(asctime)s] %(message)s"))
        root_logger.addHandler(stream_handler)

        try:
            main()
        finally:
            root_logger.removeHandler(stream_handler)
            sys.stdout, sys.stderr = orig_stdout, orig_stderr
            print(f"[*] Console output successfully saved to {log_path}")
