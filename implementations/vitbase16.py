import os
import sys
import random
import gc
import copy
import pickle
import traceback
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
import timm

warnings.filterwarnings("ignore")

# =====================================================================
# GLOBAL CONFIGURATION & OPTIMIZED HYPERPARAMETERS
# =====================================================================
CLEAN_DATASET_PATH = 'dataset/clean_qr_codes.pickle'
LABELS_PATH = 'dataset/labels.pickle'

PERTURBATIONS = [
    ('dataset/logo_qr_codes.pickle', 'result/1_vitbase16/logo_robustness', 'logo'),
    ('dataset/noise_qr_codes.pickle', 'result/1_vitbase16/noise_robustness', 'noise')
]

N_SPLITS = 10
EPOCHS = 20
PATIENCE = 5
MAX_GRAD_NORM = 1.0
SEED = 42
QR_SIZE = 69

# Optimal Hyperparameters from Optuna
LR = 1.9010245319870378e-06
WEIGHT_DECAY = 0.005292705365436975
DROPOUT_RATE = 0.1
DROP_PATH_RATE = 0.1
BATCH_SIZE = 16

NUM_WORKERS = min(os.cpu_count() or 4, 8)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('high')


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def make_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int):
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return _init_fn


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


# =====================================================================
# DATA & MODEL CLASSES
# =====================================================================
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


def load_data(clean_path, pert_path, labels_path):
    with open(clean_path, 'rb') as f:
        X_clean = np.asarray(pickle.load(f))
    with open(pert_path, 'rb') as f:
        X_pert = np.asarray(pickle.load(f))
    with open(labels_path, 'rb') as f:
        y = np.asarray(pickle.load(f)).astype(int)
    return X_clean, X_pert, y


class ViTWithAttention(nn.Module):
    """
    Wraps the timm ViT-Base/16 model.
    - When return_attn=False (during training & validation), executes native fast forward pass
      (preserving fused SDPA / FlashAttention and full head_drop regularization).
    - When return_attn=True (during test inference), intercepts attention matrices across all
      12 blocks to compute Attention Rollout in a single forward pass.
    """
    def __init__(self, drop_rate, drop_path_rate):
        super().__init__()
        self.vit = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=1,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate
        )

    def forward(self, x, return_attn: bool = False):
        if not return_attn:
            return self.vit(x)

        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)

        attn_weights = []
        for blk in self.vit.blocks:
            y = blk.norm1(x)
            B, N, C = y.shape
            qkv = blk.attn.qkv(y).reshape(B, N, 3, blk.attn.num_heads, C // blk.attn.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = blk.attn.q_norm(q), blk.attn.k_norm(k)

            attn = (q @ k.transpose(-2, -1)) * blk.attn.scale
            attn = attn.softmax(dim=-1)
            attn = blk.attn.attn_drop(attn)

            attn_weights.append(attn)

            y = (attn @ v).transpose(1, 2).reshape(B, N, C)
            y = blk.attn.proj(y)
            y = blk.attn.proj_drop(y)
            x = x + blk.drop_path1(blk.ls1(y))
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))

        x = self.vit.norm(x)
        logits = self.vit.forward_head(x)
        return logits, attn_weights


def get_model():
    return ViTWithAttention(drop_rate=DROPOUT_RATE, drop_path_rate=DROP_PATH_RATE).to(device)


def create_v13_structural_template() -> np.ndarray:
    template = np.ones((QR_SIZE, QR_SIZE), dtype=np.float32)

    def draw_finder(r0, c0):
        template[r0:r0+7, c0:c0+7] = 0.0
        template[r0+1:r0+6, c0+1:c0+6] = 1.0
        template[r0+2:r0+5, c0+2:c0+5] = 0.0

    draw_finder(0, 0)
    draw_finder(0, QR_SIZE - 7)
    draw_finder(QR_SIZE - 7, 0)
    for idx in range(8, QR_SIZE - 8):
        val = 0.0 if idx % 2 == 0 else 1.0
        template[6, idx] = val
        template[idx, 6] = val
    for r in [6, 34, 62]:
        for c in [6, 34, 62]:
            if (r < 10 and c < 10) or (r < 10 and c > 55) or (r > 55 and c < 10):
                continue
            template[r-2:r+3, c-2:c+3] = 0.0
            template[r-1:r+2, c-1:c+2] = 1.0
            template[r, c] = 0.0
    return template


# =====================================================================
# ATTENTION ROLLOUT & EVALUATION HELPERS
# =====================================================================
def calculate_attention_rollout(attn_weights) -> np.ndarray:
    """
    Computes Abnar & Zuidema's Attention Rollout on GPU and interpolates
    directly to 69x69 to match SHAP and Grad-CAM spatial dimensions.
    """
    mean_attns = [torch.mean(attn.float(), dim=1) for attn in attn_weights]
    batch_size, num_tokens, _ = mean_attns[0].shape
    eye = torch.eye(num_tokens, device=mean_attns[0].device).unsqueeze(0).expand(batch_size, -1, -1)

    joint_attentions = eye
    for attn in mean_attns:
        attn_res = attn + eye
        attn_res = attn_res / attn_res.sum(dim=-1, keepdim=True)
        joint_attentions = torch.bmm(attn_res, joint_attentions)

    # Extract [CLS] token attention over the 196 (14x14) spatial patches
    cls_attention = joint_attentions[:, 0, 1:].reshape(batch_size, 1, 14, 14)

    # Bilinearly interpolate to 69x69 QR matrix resolution
    resized_attn = torch.nn.functional.interpolate(
        cls_attention, size=(QR_SIZE, QR_SIZE), mode='bilinear', align_corners=False
    ).squeeze(1)

    # Min-Max normalize per sample to [0, 1]
    flat = resized_attn.view(batch_size, -1)
    mins = flat.min(dim=1, keepdim=True)[0].view(batch_size, 1, 1)
    maxs = flat.max(dim=1, keepdim=True)[0].view(batch_size, 1, 1)
    norm_attn = (resized_attn - mins) / (maxs - mins + 1e-8)

    return norm_attn.detach().cpu().numpy().astype(np.float32)


def predict_and_extract_rollout(model, loader):
    """Single-pass test inference returning probabilities, predictions, and 69x69 Attention Rollout maps."""
    model.eval()
    all_probs, all_preds, all_rollouts = [], [], []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits, attn_weights = model(X_batch, return_attn=True)
                logits = logits.squeeze(1)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int()

            rollout_batch = calculate_attention_rollout(attn_weights)
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_rollouts.append(rollout_batch)

    return np.array(all_probs), np.array(all_preds), np.concatenate(all_rollouts, axis=0)


def evaluate_loss(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits = model(X_batch, return_attn=False).squeeze(1)
                loss = criterion(logits, y_batch)
            total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
    }


def get_cm_category(y_val: int, pred_val: int) -> str:
    if y_val == 1 and pred_val == 1: return "TP"
    if y_val == 0 and pred_val == 1: return "FP"
    if y_val == 1 and pred_val == 0: return "FN"
    return "TN"


def run_statistical_tests(fold_df: pd.DataFrame, obs_df: pd.DataFrame) -> dict:
    clean_acc = fold_df["Clean_Accuracy"].values
    pert_acc = fold_df["Pert_Accuracy"].values
    clean_auc = fold_df["Clean_AUC"].values
    pert_auc = fold_df["Pert_AUC"].values

    if np.allclose(clean_acc, pert_acc):
        wilcox_acc_stat, wilcox_acc_p = 0.0, 1.0
    else:
        res_acc = wilcoxon(clean_acc, pert_acc, zero_method='zsplit', alternative='two-sided')
        wilcox_acc_stat, wilcox_acc_p = float(res_acc.statistic), float(res_acc.pvalue)

    if np.allclose(clean_auc, pert_auc):
        wilcox_auc_stat, wilcox_auc_p = 0.0, 1.0
    else:
        res_auc = wilcoxon(clean_auc, pert_auc, zero_method='zsplit', alternative='two-sided')
        wilcox_auc_stat, wilcox_auc_p = float(res_auc.statistic), float(res_auc.pvalue)

    c_corr = obs_df["Clean_Correct"].values
    p_corr = obs_df["Perturbed_Correct"].values

    n_11 = int(np.sum((c_corr == 1) & (p_corr == 1)))
    n_10 = int(np.sum((c_corr == 1) & (p_corr == 0)))
    n_01 = int(np.sum((c_corr == 0) & (p_corr == 1)))
    n_00 = int(np.sum((c_corr == 0) & (p_corr == 0)))

    table = [[n_11, n_10], [n_01, n_00]]
    discordant = n_10 + n_01
    if discordant == 0:
        mcnemar_stat, mcnemar_p = 0.0, 1.0
    else:
        mc_res = mcnemar(table, exact=(discordant < 25), correction=True)
        mcnemar_stat, mcnemar_p = float(mc_res.statistic), float(mc_res.pvalue)

    mean_c_acc, mean_p_acc = float(np.mean(clean_acc)), float(np.mean(pert_acc))
    mean_c_auc, mean_p_auc = float(np.mean(clean_auc)), float(np.mean(pert_auc))

    return {
        "Clean_Acc_Mean": mean_c_acc, "Clean_Acc_SD": float(np.std(clean_acc, ddof=1)),
        "Pert_Acc_Mean": mean_p_acc, "Pert_Acc_SD": float(np.std(pert_acc, ddof=1)),
        "Acc_Drop": mean_c_acc - mean_p_acc,
        "Acc_Retention_Pct": (mean_p_acc / mean_c_acc) * 100.0 if mean_c_acc > 0 else 0.0,
        "Wilcoxon_Acc_p": wilcox_acc_p,
        "Clean_AUC_Mean": mean_c_auc, "Pert_AUC_Mean": mean_p_auc,
        "AUC_Drop": mean_c_auc - mean_p_auc,
        "AUC_Retention_Pct": (mean_p_auc / mean_c_auc) * 100.0 if mean_c_auc > 0 else 0.0,
        "Wilcoxon_AUC_p": wilcox_auc_p,
        "McNemar_CleanOnly_Correct (n10)": n_10, "McNemar_p": mcnemar_p,
    }


# =====================================================================
# STANDARD DEEP LEARNING PLOTTING FUNCTIONS
# =====================================================================
def plot_training_loss_curves(fold_train_losses, fold_val_losses, output_dir, prefix):
    """
    Plots fold-averaged training and validation BCE loss curves across epochs
    with +/- 1 SD shaded confidence bands.
    """
    max_epochs = max(len(l) for l in fold_train_losses)
    train_mat = np.full((len(fold_train_losses), max_epochs), np.nan)
    val_mat = np.full((len(fold_val_losses), max_epochs), np.nan)

    for i, (tr, va) in enumerate(zip(fold_train_losses, fold_val_losses)):
        train_mat[i, :len(tr)] = tr
        val_mat[i, :len(va)] = va

    epochs = np.arange(1, max_epochs + 1)
    tr_mean, tr_sd = np.nanmean(train_mat, axis=0), np.nanstd(train_mat, axis=0)
    va_mean, va_sd = np.nanmean(val_mat, axis=0), np.nanstd(val_mat, axis=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, tr_mean, color="#1f77b4", lw=2, label="Train Loss (Mean)")
    ax.fill_between(epochs, tr_mean - tr_sd, tr_mean + tr_sd, color="#1f77b4", alpha=0.18)

    ax.plot(epochs, va_mean, color="#d62728", lw=2, label="Validation Loss (Mean)")
    ax.fill_between(epochs, va_mean - va_sd, va_mean + va_sd, color="#d62728", alpha=0.18)

    ax.set_title(f"ViT-Base/16 ({prefix.upper()}): Training vs. Validation Loss Across Folds", fontsize=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("BCEWithLogits Loss", fontsize=11)
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_ViTBase16_1_training_validation_loss.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_confusion_matrices(y_true, clean_preds, pert_preds, output_dir, prefix):
    """
    Plots side-by-side 2x2 confusion matrices (raw counts + row-normalized %)
    for Clean vs. Perturbed out-of-fold test predictions.
    """
    class_names = ["Benign (0)", "Phishing (1)"]
    configs = [
        ("Clean Test Set", clean_preds, "Blues"),
        (f"Perturbed Test Set ({prefix.upper()})", pert_preds, "Oranges"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (title, preds, cmap) in zip(axes, configs):
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap, vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=class_names,
            yticklabels=class_names,
            ylabel="True Label",
            xlabel="Predicted Label",
            title=title,
        )

        for r in range(2):
            for c in range(2):
                text_color = "white" if cm_norm[r, c] > 0.55 else "black"
                ax.text(
                    c, r,
                    f"{cm[r, c]}\n({cm_norm[r, c]*100:.1f}%)",
                    ha="center", va="center", color=text_color, fontsize=11, fontweight="bold"
                )

    fig.suptitle(f"ViT-Base/16 ({prefix.upper()}): Out-of-Fold Confusion Matrices", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_ViTBase16_2_confusion_matrices.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_roc_and_pr_curves(y_true, clean_probs, pert_probs, fold_indices, output_dir, prefix):
    """
    Plots fold-averaged ROC curves (with AUC +/- SD) and Precision-Recall curves
    (with AP +/- SD) comparing Clean vs. Perturbed performance.
    """
    fpr_grid = np.linspace(0, 1, 200)
    recall_grid = np.linspace(0, 1, 200)

    clean_tprs, pert_tprs = [], []
    clean_aucs, pert_aucs = [], []
    clean_precs, pert_precs = [], []
    clean_aps, pert_aps = [], []

    for test_idx in fold_indices:
        yt = y_true[test_idx]
        cp = clean_probs[test_idx]
        pp = pert_probs[test_idx]

        # ROC
        fpr_c, tpr_c, _ = roc_curve(yt, cp)
        fpr_p, tpr_p, _ = roc_curve(yt, pp)
        clean_tprs.append(np.interp(fpr_grid, fpr_c, tpr_c))
        pert_tprs.append(np.interp(fpr_grid, fpr_p, tpr_p))
        clean_tprs[-1][0] = 0.0
        pert_tprs[-1][0] = 0.0
        clean_aucs.append(roc_auc_score(yt, cp))
        pert_aucs.append(roc_auc_score(yt, pp))

        # Precision-Recall (reverse for ascending recall interpolation)
        prec_c, rec_c, _ = precision_recall_curve(yt, cp)
        prec_p, rec_p, _ = precision_recall_curve(yt, pp)
        clean_precs.append(np.interp(recall_grid, rec_c[::-1], prec_c[::-1]))
        pert_precs.append(np.interp(recall_grid, rec_p[::-1], prec_p[::-1]))
        clean_aps.append(average_precision_score(yt, cp))
        pert_aps.append(average_precision_score(yt, pp))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- Panel 1: ROC Curve ---
    ax = axes[0]
    c_tpr_m, c_tpr_sd = np.mean(clean_tprs, axis=0), np.std(clean_tprs, axis=0)
    p_tpr_m, p_tpr_sd = np.mean(pert_tprs, axis=0), np.std(pert_tprs, axis=0)

    ax.plot(fpr_grid, c_tpr_m, color="#1f77b4", lw=2,
            label=f"Clean (AUC = {np.mean(clean_aucs):.4f} ± {np.std(clean_aucs):.4f})")
    ax.fill_between(fpr_grid, np.clip(c_tpr_m - c_tpr_sd, 0, 1), np.clip(c_tpr_m + c_tpr_sd, 0, 1),
                    color="#1f77b4", alpha=0.18)

    ax.plot(fpr_grid, p_tpr_m, color="#d62728", lw=2,
            label=f"{prefix.upper()} (AUC = {np.mean(pert_aucs):.4f} ± {np.std(pert_aucs):.4f})")
    ax.fill_between(fpr_grid, np.clip(p_tpr_m - p_tpr_sd, 0, 1), np.clip(p_tpr_m + p_tpr_sd, 0, 1),
                    color="#d62728", alpha=0.18)

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Chance")
    ax.set_title("Mean ROC Curve (10-Fold CV)", fontsize=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    # --- Panel 2: Precision-Recall Curve ---
    ax = axes[1]
    c_pr_m, c_pr_sd = np.mean(clean_precs, axis=0), np.std(clean_precs, axis=0)
    p_pr_m, p_pr_sd = np.mean(pert_precs, axis=0), np.std(pert_precs, axis=0)

    ax.plot(recall_grid, c_pr_m, color="#1f77b4", lw=2,
            label=f"Clean (AP = {np.mean(clean_aps):.4f} ± {np.std(clean_aps):.4f})")
    ax.fill_between(recall_grid, np.clip(c_pr_m - c_pr_sd, 0, 1), np.clip(c_pr_m + c_pr_sd, 0, 1),
                    color="#1f77b4", alpha=0.18)

    ax.plot(recall_grid, p_pr_m, color="#d62728", lw=2,
            label=f"{prefix.upper()} (AP = {np.mean(pert_aps):.4f} ± {np.std(pert_aps):.4f})")
    ax.fill_between(recall_grid, np.clip(p_pr_m - p_pr_sd, 0, 1), np.clip(p_pr_m + p_pr_sd, 0, 1),
                    color="#d62728", alpha=0.18)

    baseline_pos = float(np.mean(y_true))
    ax.axhline(baseline_pos, color="k", linestyle="--", lw=1, alpha=0.6, label=f"Baseline ({baseline_pos:.2f})")
    ax.set_title("Mean Precision-Recall Curve (10-Fold CV)", fontsize=12)
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", frameon=True)

    fig.suptitle(f"ViT-Base/16 ({prefix.upper()}): Threshold-Independent Classification Performance", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_ViTBase16_3_roc_pr_curves.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_probability_distributions(y_true, clean_probs, pert_probs, output_dir, prefix):
    """
    Plots predicted phishing probability histograms by ground-truth class
    for Clean vs. Perturbed test sets to visualize confidence shifts across 0.5.
    """
    bins = np.linspace(0, 1, 26)
    configs = [
        ("Clean Test Set", clean_probs),
        (f"Perturbed Test Set ({prefix.upper()})", pert_probs),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (title, probs) in zip(axes, configs):
        ax.hist(probs[y_true == 0], bins=bins, alpha=0.65, color="#1f77b4", density=True, label="True Benign (0)")
        ax.hist(probs[y_true == 1], bins=bins, alpha=0.65, color="#d62728", density=True, label="True Phishing (1)")
        ax.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Decision Threshold (0.5)")
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("Predicted Phishing Probability", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper center", frameon=True)

    axes[0].set_ylabel("Density", fontsize=11)
    fig.suptitle(f"ViT-Base/16 ({prefix.upper()}): Predicted Probability Confidence Shift", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_ViTBase16_4_probability_distributions.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


# =====================================================================
# XAI (ATTENTION ROLLOUT) PLOTTING FUNCTIONS (69x69)
# =====================================================================
def plot_global_rollout_comparison(attn_clean, attn_pert, output_dir, prefix, template_bg):
    avg_clean = np.mean(attn_clean, axis=0)
    avg_pert = np.mean(attn_pert, axis=0)
    delta_attn = avg_pert - avg_clean

    vmax_main = max(float(np.max(avg_clean)), float(np.max(avg_pert)), 1e-9)
    vmax_delta = max(float(np.max(np.abs(delta_attn))), 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im0 = axes[0].imshow(avg_clean, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
    axes[0].set_title("ViT-Base/16: Clean Baseline\nMean Attention Rollout", fontsize=11)
    axes[0].axis('off')
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im1 = axes[1].imshow(avg_pert, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
    axes[1].set_title("ViT-Base/16: Under Perturbation\nMean Attention Rollout", fontsize=11)
    axes[1].axis('off')
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im2 = axes[2].imshow(delta_attn, cmap='PRGn', vmin=-vmax_delta, vmax=vmax_delta, alpha=0.82, interpolation='nearest')
    axes[2].set_title("Attention Shift (Pert - Clean)\nPink = Suppressed | Green = Hijacked", fontsize=11)
    axes[2].axis('off')
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_ViTBase16_5_global_rollout_comparison.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_clean_predicted_class_rollout_shift(attn_clean, attn_pert, clean_preds, output_dir, prefix, template_bg):
    """
    Plots clean-to-perturbed Attention Rollout shifts grouped by how samples were
    classified on the clean dataset:
      - Row 1: Samples predicted Benign (clean_preds == 0)
      - Row 2: Samples predicted Phishing (clean_preds == 1)
    """
    cohorts = [
        ("Clean-Predicted Benign (Pred = 0)", clean_preds == 0),
        ("Clean-Predicted Phishing (Pred = 1)", clean_preds == 1),
    ]

    cohort_stats = []
    vmax_main = 1e-9
    vmax_delta = 1e-9

    for label, mask in cohorts:
        count = int(np.sum(mask))
        if count > 0:
            avg_clean = np.mean(attn_clean[mask], axis=0)
            avg_pert = np.mean(attn_pert[mask], axis=0)
            delta_attn = avg_pert - avg_clean
            vmax_main = max(vmax_main, float(np.max(avg_clean)), float(np.max(avg_pert)))
            vmax_delta = max(vmax_delta, float(np.max(np.abs(delta_attn))))
        else:
            avg_clean = np.zeros((QR_SIZE, QR_SIZE), dtype=np.float32)
            avg_pert = np.zeros((QR_SIZE, QR_SIZE), dtype=np.float32)
            delta_attn = np.zeros((QR_SIZE, QR_SIZE), dtype=np.float32)
        cohort_stats.append((label, count, avg_clean, avg_pert, delta_attn))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for row_idx, (label, count, avg_clean, avg_pert, delta_attn) in enumerate(cohort_stats):
        axes[row_idx, 0].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
        im0 = axes[row_idx, 0].imshow(avg_clean, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
        axes[row_idx, 0].set_title(f"{label}\nClean Mean Rollout (n = {count})", fontsize=10.5)
        axes[row_idx, 0].axis('off')
        fig.colorbar(im0, ax=axes[row_idx, 0], fraction=0.046, pad=0.04)

        axes[row_idx, 1].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
        im1 = axes[row_idx, 1].imshow(avg_pert, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
        axes[row_idx, 1].set_title(f"{label}\nPerturbed Mean Rollout (n = {count})", fontsize=10.5)
        axes[row_idx, 1].axis('off')
        fig.colorbar(im1, ax=axes[row_idx, 1], fraction=0.046, pad=0.04)

        axes[row_idx, 2].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
        im2 = axes[row_idx, 2].imshow(delta_attn, cmap='PRGn', vmin=-vmax_delta, vmax=vmax_delta, alpha=0.82, interpolation='nearest')
        axes[row_idx, 2].set_title(f"{label}: Attention Shift (Pert - Clean)\nPink = Suppressed | Green = Hijacked", fontsize=10.5)
        axes[row_idx, 2].axis('off')
        fig.colorbar(im2, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)

    fig.suptitle(f"ViT-Base/16 ({prefix.upper()}): Clean-Predicted Class Rollout Shift (Clean -> Perturbed)", fontsize=13, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, f"{prefix}_ViTBase16_6_clean_predicted_class_rollout_shift.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


# =====================================================================
# MAIN K-FOLD ROBUSTNESS PIPELINE
# =====================================================================
def main():
    seed_everything(SEED)
    template_bg = create_v13_structural_template()

    for pert_path, out_dir, prefix in PERTURBATIONS:
        print(f"\n{'='*50}")
        print(f"[*] Starting ViT-Base/16 Robustness Evaluation: {prefix.upper()} Perturbation")
        print(f"{'='*50}")

        if not os.path.exists(CLEAN_DATASET_PATH) or not os.path.exists(pert_path):
            print(f"[!] Warning: Datasets not found for {prefix}. Skipping...")
            continue

        os.makedirs(out_dir, exist_ok=True)
        print(f"[*] Loading datasets for {prefix}...")
        X_clean, X_pert, y = load_data(CLEAN_DATASET_PATH, pert_path, LABELS_PATH)

        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

        all_observations = []
        all_fold_metrics = []
        fold_train_losses = []
        fold_val_losses = []
        fold_test_indices = []

        oof_attn_clean = np.zeros((len(y), QR_SIZE, QR_SIZE), dtype=np.float32)
        oof_attn_pert = np.zeros((len(y), QR_SIZE, QR_SIZE), dtype=np.float32)
        oof_clean_probs = np.zeros(len(y), dtype=np.float32)
        oof_pert_probs = np.zeros(len(y), dtype=np.float32)
        oof_clean_preds = np.zeros(len(y), dtype=int)
        oof_pert_preds = np.zeros(len(y), dtype=int)

        for fold, (train_idx, test_idx) in enumerate(skf.split(X_clean, y)):
            fold_seed = SEED + fold * 1000
            seed_everything(fold_seed)
            g_train = torch.Generator()
            g_train.manual_seed(fold_seed)
            worker_init = make_worker_init_fn(fold_seed)
            print(f"\n    -> Training Fold {fold + 1}/{N_SPLITS}...")
            fold_test_indices.append(test_idx)

            train_sub_idx, val_idx = train_test_split(
                train_idx, test_size=0.15, random_state=SEED, stratify=y[train_idx]
            )

            train_loader = DataLoader(
                QRDataset(X_clean[train_sub_idx], y[train_sub_idx]),
                batch_size=BATCH_SIZE, shuffle=True,
                num_workers=NUM_WORKERS, pin_memory=True,
                persistent_workers=(NUM_WORKERS > 0),
                generator=g_train,
                worker_init_fn=worker_init if NUM_WORKERS > 0 else None
            )
            val_loader = DataLoader(
                QRDataset(X_clean[val_idx], y[val_idx]),
                batch_size=BATCH_SIZE, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=True,
                persistent_workers=(NUM_WORKERS > 0)
            )
            clean_test_loader = DataLoader(
                QRDataset(X_clean[test_idx], y[test_idx]),
                batch_size=BATCH_SIZE, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=True
            )
            pert_test_loader = DataLoader(
                QRDataset(X_pert[test_idx], y[test_idx]),
                batch_size=BATCH_SIZE, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=True
            )

            model = get_model()
            optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
            criterion = nn.BCEWithLogitsLoss()
            scaler = torch.amp.GradScaler('cuda')

            best_val_loss = float('inf')
            best_model_weights = None
            epochs_no_improve = 0
            epoch_train_losses = []
            epoch_val_losses = []

            for epoch in range(EPOCHS):
                model.train()
                running_train_loss = 0.0
                for X_batch, y_batch in train_loader:
                    X_batch = X_batch.to(device, non_blocking=True)
                    y_batch = y_batch.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast('cuda'):
                        logits = model(X_batch, return_attn=False).squeeze(1)
                        loss = criterion(logits, y_batch)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                    running_train_loss += loss.item() * len(y_batch)

                train_loss = running_train_loss / len(train_loader.dataset)
                val_loss = evaluate_loss(model, val_loader, criterion)
                scheduler.step()
                epoch_train_losses.append(train_loss)
                epoch_val_losses.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_weights = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if epochs_no_improve >= PATIENCE:
                    print(f"        Early stopping at Epoch {epoch + 1} (Val Loss: {best_val_loss:.4f})")
                    break

            fold_train_losses.append(epoch_train_losses)
            fold_val_losses.append(epoch_val_losses)

            if best_model_weights is not None:
                model.load_state_dict(best_model_weights)

            print(f"        Evaluating Robustness & Extracting Attention Rollout on Test Set...")
            clean_probs, clean_preds, fold_attn_clean = predict_and_extract_rollout(model, clean_test_loader)
            pert_probs, pert_preds, fold_attn_pert = predict_and_extract_rollout(model, pert_test_loader)

            oof_clean_probs[test_idx] = clean_probs
            oof_pert_probs[test_idx] = pert_probs
            oof_clean_preds[test_idx] = clean_preds
            oof_pert_preds[test_idx] = pert_preds
            oof_attn_clean[test_idx] = fold_attn_clean
            oof_attn_pert[test_idx] = fold_attn_pert

            c_m = compute_metrics(y[test_idx], clean_preds, clean_probs)
            p_m = compute_metrics(y[test_idx], pert_preds, pert_probs)

            all_fold_metrics.append({
                "Model": "ViT-Base/16", "Fold": fold + 1,
                "Clean_Accuracy": c_m["Accuracy"], "Pert_Accuracy": p_m["Accuracy"],
                "Acc_Drop": c_m["Accuracy"] - p_m["Accuracy"],
                "Clean_Precision": c_m["Precision"], "Pert_Precision": p_m["Precision"],
                "Clean_Recall": c_m["Recall"], "Pert_Recall": p_m["Recall"],
                "Clean_F1": c_m["F1"], "Pert_F1": p_m["F1"],
                "Clean_AUC": c_m["AUC"], "Pert_AUC": p_m["AUC"],
                "AUC_Drop": c_m["AUC"] - p_m["AUC"],
            })

            for i, global_idx in enumerate(test_idx):
                true_label = int(y[global_idx])
                all_observations.append({
                    "Fold_ID": fold + 1,
                    "Model_Name": "ViT-Base/16",
                    "Global_Sample_Index": int(global_idx),
                    "True_Label": true_label,
                    "Clean_Prob": float(clean_probs[i]),
                    "Clean_Pred": int(clean_preds[i]),
                    "Perturbed_Prob": float(pert_probs[i]),
                    "Perturbed_Pred": int(pert_preds[i]),
                    "Clean_Correct": int(clean_preds[i] == true_label),
                    "Perturbed_Correct": int(pert_preds[i] == true_label),
                    "Clean_CM": get_cm_category(true_label, int(clean_preds[i])),
                    "Perturbed_CM": get_cm_category(true_label, int(pert_preds[i])),
                })

            del model, optimizer, scheduler, criterion, scaler
            del train_loader, val_loader, clean_test_loader, pert_test_loader
            gc.collect()
            torch.cuda.empty_cache()

        obs_df = pd.DataFrame(all_observations)
        fold_df = pd.DataFrame(all_fold_metrics)
        stats_df = pd.DataFrame([{"Model": "ViT-Base/16", **run_statistical_tests(fold_df, obs_df)}])

        obs_df.to_csv(os.path.join(out_dir, f"{prefix}_vitbase16_raw_observations.csv"), index=False)
        fold_df.to_csv(os.path.join(out_dir, f"{prefix}_vitbase16_fold_metrics.csv"), index=False)
        stats_df.to_csv(os.path.join(out_dir, f"{prefix}_vitbase16_statistical_summary.csv"), index=False)

        print(f"\n    -> Plotting Standard DL & XAI Visualizations for {prefix.upper()}...")
        plot_training_loss_curves(fold_train_losses, fold_val_losses, out_dir, prefix)
        plot_confusion_matrices(y, oof_clean_preds, oof_pert_preds, out_dir, prefix)
        plot_roc_and_pr_curves(y, oof_clean_probs, oof_pert_probs, fold_test_indices, out_dir, prefix)
        plot_probability_distributions(y, oof_clean_probs, oof_pert_probs, out_dir, prefix)
        plot_global_rollout_comparison(oof_attn_clean, oof_attn_pert, out_dir, prefix, template_bg)
        plot_clean_predicted_class_rollout_shift(oof_attn_clean, oof_attn_pert, oof_clean_preds, out_dir, prefix, template_bg)

        print(f"\n[*] {prefix.upper()} evaluation complete.")
        display_cols = ["Model", "Clean_Acc_Mean", "Pert_Acc_Mean", "Acc_Drop", "Wilcoxon_Acc_p", "McNemar_CleanOnly_Correct (n10)", "McNemar_p"]
        print(stats_df[display_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    log_dir = "result/1_vitbase16/robustness_logs"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "vitbase16_kfold_evaluation.log")

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    with open(log_path, "w", encoding="utf-8") as log_file:
        sys.stdout = DualLogger(orig_stdout, log_file)
        sys.stderr = DualLogger(orig_stderr, log_file)
        try:
            print("[*] Starting ViT-Base/16 K-Fold Execution with Logging...")
            main()
        except Exception:
            print("\n[!] FATAL ERROR ENCOUNTERED:")
            traceback.print_exc()
        finally:
            sys.stdout, sys.stderr = orig_stdout, orig_stderr
            print(f"\n[*] Console output successfully saved to {log_path}")
