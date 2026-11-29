import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import logging
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from xai_quantitative_metrics import evaluate_and_archive_xai

warnings.filterwarnings("ignore", category=UserWarning)

# =====================================================================
# GLOBAL CONFIGURATION
# =====================================================================
CLEAN_DATASET_PATH = 'dataset/clean_qr_codes.pickle'
LABELS_PATH = 'dataset/labels.pickle'

# List of perturbation experiments to run sequentially
# Format: (Perturbed Dataset Path, Output Directory, File Prefix)
PERTURBATIONS = [
    ('dataset/logo_qr_codes.pickle', 'result/cml2/logo_robustness', 'logo'),
    ('dataset/noise_qr_codes.pickle', 'result/cml2/noise_robustness', 'noise')
]

N_SPLITS = 10
QR_SIZE = 69
SEED = 42

# Toggle False for Mean Absolute SHAP (magnitude), True for Signed SHAP (direction)
USE_SIGNED_SHAP_FOR_CM = False

# Toggle True if you want to run slow KernelExplainer on a subsample for Naive Bayes
ENABLE_NB_KERNEL_SHAP = False
NB_SHAP_BG_SIZE = 25
NB_SHAP_TEST_SUBSAMPLE = 50

# =====================================================================
# LOGGING CONFIGURATION
# =====================================================================
# 2. Add this block to configure the logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler("robustness_evaluation.log", mode='w'), # Saves to this file
        logging.StreamHandler()                                     # Prints to the terminal
    ]
)

# =====================================================================
# HELPER FUNCTIONS
# =====================================================================
def load_data(clean_path, pert_path, labels_path):
    with open(clean_path, 'rb') as f:
        X_clean = np.asarray(pickle.load(f)).reshape(-1, QR_SIZE * QR_SIZE).astype(np.float32)
    with open(pert_path, 'rb') as f:
        X_pert = np.asarray(pickle.load(f)).reshape(-1, QR_SIZE * QR_SIZE).astype(np.float32)
    with open(labels_path, 'rb') as f:
        y = np.asarray(pickle.load(f)).astype(int)
    return X_clean, X_pert, y

def get_models():
    return {
        "XGBoost": XGBClassifier(learning_rate=0.2, n_estimators=150, random_state=SEED, eval_metric='logloss'),
        "LightGBM": LGBMClassifier(learning_rate=0.1, n_estimators=200, random_state=SEED, verbosity=-1),
        "Random_Forest": RandomForestClassifier(max_depth=20, n_estimators=100, random_state=SEED, n_jobs=-1),
        "Logistic_Regression": LogisticRegression(C=0.1, solver='liblinear', random_state=SEED),
        "Decision_Tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=1, random_state=SEED),
        "Naive_Bayes": GaussianNB(),
    }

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

def extract_phishing_shap(shap_values) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1], dtype=np.float32)
    shap_arr = np.asarray(shap_values, dtype=np.float32)
    if shap_arr.ndim == 3:
        return shap_arr[:, :, 1]
    return shap_arr

def compute_fold_shap(name, model, X_train, X_test_clean, X_test_pert):
    if name in ["XGBoost", "LightGBM", "Random_Forest", "Decision_Tree"]:
        explainer = shap.TreeExplainer(model)
        s_clean = extract_phishing_shap(explainer.shap_values(X_test_clean))
        s_pert = extract_phishing_shap(explainer.shap_values(X_test_pert))
        return s_clean, s_pert
    elif name == "Logistic_Regression":
        explainer = shap.LinearExplainer(model, X_train)
        s_clean = extract_phishing_shap(explainer.shap_values(X_test_clean))
        s_pert = extract_phishing_shap(explainer.shap_values(X_test_pert))
        return s_clean, s_pert
    elif name == "Naive_Bayes" and ENABLE_NB_KERNEL_SHAP:
        bg_summary = shap.kmeans(X_train, NB_SHAP_BG_SIZE)
        explainer = shap.KernelExplainer(model.predict_proba, bg_summary)
        s_clean = np.zeros_like(X_test_clean, dtype=np.float32)
        s_pert = np.zeros_like(X_test_pert, dtype=np.float32)
        sub_n = min(NB_SHAP_TEST_SUBSAMPLE, len(X_test_clean))
        s_clean[:sub_n] = extract_phishing_shap(explainer.shap_values(X_test_clean[:sub_n], nsamples=100))
        s_pert[:sub_n] = extract_phishing_shap(explainer.shap_values(X_test_pert[:sub_n], nsamples=100))
        return s_clean, s_pert
    return None, None

def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
    }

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
        use_exact = discordant < 25
        mc_res = mcnemar(table, exact=use_exact, correction=True)
        mcnemar_stat, mcnemar_p = float(mc_res.statistic), float(mc_res.pvalue)

    mean_c_acc, mean_p_acc = float(np.mean(clean_acc)), float(np.mean(pert_acc))
    mean_c_auc, mean_p_auc = float(np.mean(clean_auc)), float(np.mean(pert_auc))

    return {
        "Clean_Acc_Mean": mean_c_acc, "Clean_Acc_SD": float(np.std(clean_acc, ddof=1)),
        "Pert_Acc_Mean": mean_p_acc, "Pert_Acc_SD": float(np.std(pert_acc, ddof=1)),
        "Acc_Drop": mean_c_acc - mean_p_acc,
        "Acc_Retention_Pct": (mean_p_acc / mean_c_acc) * 100.0 if mean_c_acc > 0 else 0.0,
        "Wilcoxon_Acc_Stat": wilcox_acc_stat, "Wilcoxon_Acc_p": wilcox_acc_p,
        "Clean_AUC_Mean": mean_c_auc, "Pert_AUC_Mean": mean_p_auc,
        "AUC_Drop": mean_c_auc - mean_p_auc,
        "AUC_Retention_Pct": (mean_p_auc / mean_c_auc) * 100.0 if mean_c_auc > 0 else 0.0,
        "Wilcoxon_AUC_Stat": wilcox_auc_stat, "Wilcoxon_AUC_p": wilcox_auc_p,
        "McNemar_Both_Correct (n11)": n_11, "McNemar_CleanOnly_Correct (n10)": n_10,
        "McNemar_PertOnly_Correct (n01)": n_01, "McNemar_Both_Wrong (n00)": n_00,
        "McNemar_Stat": mcnemar_stat, "McNemar_p": mcnemar_p,
    }

def _reduce_shap(shap_subset: np.ndarray) -> np.ndarray:
    if USE_SIGNED_SHAP_FOR_CM:
        return np.mean(shap_subset, axis=0).reshape(QR_SIZE, QR_SIZE)
    return np.mean(np.abs(shap_subset), axis=0).reshape(QR_SIZE, QR_SIZE)

def plot_global_shap_comparison(shap_clean, shap_pert, model_name, output_dir, prefix, template_bg):
    avg_clean = np.mean(np.abs(shap_clean), axis=0).reshape(QR_SIZE, QR_SIZE)
    avg_pert = np.mean(np.abs(shap_pert), axis=0).reshape(QR_SIZE, QR_SIZE)
    delta_shap = avg_pert - avg_clean

    vmax_main = max(float(np.max(avg_clean)), float(np.max(avg_pert)), 1e-9)
    vmax_delta = max(float(np.max(np.abs(delta_shap))), 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im0 = axes[0].imshow(avg_clean, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
    axes[0].set_title(f"{model_name}: Clean Baseline\nMean |SHAP|", fontsize=11)
    axes[0].axis('off')
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im1 = axes[1].imshow(avg_pert, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
    axes[1].set_title(f"{model_name}: Under Perturbation\nMean |SHAP|", fontsize=11)
    axes[1].axis('off')
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im2 = axes[2].imshow(delta_shap, cmap='PRGn', vmin=-vmax_delta, vmax=vmax_delta, alpha=0.82, interpolation='nearest')
    axes[2].set_title(f"{model_name}: Attention Shift (Pert - Clean)\nPurple = Suppressed | Green = Hijacked", fontsize=11)
    axes[2].axis('off')
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_{model_name}_1_global_shap_comparison.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)

def plot_confusion_matrix_shap(shap_pert, y_true, pert_preds, model_name, output_dir, prefix, template_bg):
    masks = {
        "True Positive (TP)\n[Phishing Correctly Detected]": (y_true == 1) & (pert_preds == 1),
        "False Positive (FP)\n[Benign Misclassified as Phishing]": (y_true == 0) & (pert_preds == 1),
        "False Negative (FN)\n[Phishing Evaded Detection]": (y_true == 1) & (pert_preds == 0),
        "True Negative (TN)\n[Benign Correctly Classified]": (y_true == 0) & (pert_preds == 0),
    }
    grids = {}
    for title, mask in masks.items():
        if np.any(mask):
            grids[title] = (_reduce_shap(shap_pert[mask]), int(np.sum(mask)))
        else:
            grids[title] = (np.zeros((QR_SIZE, QR_SIZE), dtype=np.float32), 0)

    all_vals = np.concatenate([g[0].ravel() for g in grids.values()])
    if USE_SIGNED_SHAP_FOR_CM:
        vmax = max(float(np.max(np.abs(all_vals))), 1e-9)
        vmin = -vmax
        cmap = 'RdBu_r'
    else:
        vmin = 0.0
        vmax = max(float(np.max(all_vals)), 1e-9)
        cmap = 'hot'

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    for ax, (title, (grid, count)) in zip(axes.flat, grids.items()):
        ax.imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.82, interpolation='nearest')
        ax.set_title(f"{title}\n(n = {count})", fontsize=10.5)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    mode_label = "Signed SHAP" if USE_SIGNED_SHAP_FOR_CM else "Mean |SHAP|"
    fig.suptitle(f"{model_name}: Perturbed Activation Maps by Confusion Matrix Outcome ({mode_label})", fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, f"{prefix}_{model_name}_2_perturbed_TP_FP_TN_FN_shap.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)

def plot_adversarial_flips_shap(shap_clean, shap_pert, clean_preds, pert_preds, y_true, model_name, output_dir, prefix, template_bg):
    flip_mask = (clean_preds == y_true) & (pert_preds != y_true)
    flip_count = int(np.sum(flip_mask))
    if flip_count == 0:
        return

    clean_flip_grid = np.mean(np.abs(shap_clean[flip_mask]), axis=0).reshape(QR_SIZE, QR_SIZE)
    pert_flip_grid = np.mean(np.abs(shap_pert[flip_mask]), axis=0).reshape(QR_SIZE, QR_SIZE)
    diff_grid = pert_flip_grid - clean_flip_grid

    vmax_main = max(float(np.max(clean_flip_grid)), float(np.max(pert_flip_grid)), 1e-9)
    vmax_diff = max(float(np.max(np.abs(diff_grid))), 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im0 = axes[0].imshow(clean_flip_grid, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
    axes[0].set_title(f"Clean (Correctly Classified)\n(n = {flip_count} flipped samples)", fontsize=10.5)
    axes[0].axis('off')
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im1 = axes[1].imshow(pert_flip_grid, cmap='hot', vmin=0, vmax=vmax_main, alpha=0.82, interpolation='nearest')
    axes[1].set_title(f"Perturbed (Misclassified / Fooled)\n(n = {flip_count} flipped samples)", fontsize=10.5)
    axes[1].axis('off')
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
    im2 = axes[2].imshow(diff_grid, cmap='PRGn', vmin=-vmax_diff, vmax=vmax_diff, alpha=0.82, interpolation='nearest')
    axes[2].set_title("Hijacked Regions on Fooled Samples\n(Perturbed - Clean)", fontsize=10.5)
    axes[2].axis('off')
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(f"{model_name}: Explainability of Successful Adversarial Flips", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_{model_name}_3_adversarial_flips_shap.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)

def plot_intrinsic_whitebox(name, model, output_dir, prefix, template_bg):
    if name == "Logistic_Regression":
        weights_2d = model.coef_[0].reshape(QR_SIZE, QR_SIZE)
        vmax = max(float(np.max(np.abs(weights_2d))), 1e-9)
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
        im = ax.imshow(weights_2d, cmap='RdBu_r', vmin=-vmax, vmax=vmax, alpha=0.82, interpolation='nearest')
        ax.set_title("Logistic Regression: Learned Coefficient Weights\nRed = Phishing | Blue = Benign", fontsize=11)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{prefix}_Logistic_Regression_whitebox_xai.png"), dpi=200, bbox_inches='tight')
        plt.close(fig)
    elif name == "Naive_Bayes":
        mean_diff = (model.theta_[1] - model.theta_[0]).reshape(QR_SIZE, QR_SIZE)
        vmax = max(float(np.max(np.abs(mean_diff))), 1e-9)
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.imshow(template_bg, cmap='gray', alpha=0.22, interpolation='nearest')
        im = ax.imshow(mean_diff, cmap='PRGn', vmin=-vmax, vmax=vmax, alpha=0.82, interpolation='nearest')
        ax.set_title("Naive Bayes: Class Conditional Mean Difference\nGreen = Phishing Indicator", fontsize=11)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{prefix}_Naive_Bayes_whitebox_xai.png"), dpi=200, bbox_inches='tight')
        plt.close(fig)
    elif name == "Decision_Tree":
        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(model, ax=ax, filled=True, class_names=["Benign", "Phishing"], max_depth=3, fontsize=9, proportion=True)
        ax.set_title("Decision Tree: Global Decision Split Logic (Depth 3)", fontsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{prefix}_Decision_Tree_whitebox_xai.png"), dpi=300)
        plt.close(fig)

def get_cm_category(y_val: int, pred_val: int) -> str:
    if y_val == 1 and pred_val == 1: return "TP"
    if y_val == 0 and pred_val == 1: return "FP"
    if y_val == 1 and pred_val == 0: return "FN"
    return "TN"

# =====================================================================
# MAIN EXECUTION LOOP
# =====================================================================
def main():
    template_bg = create_v13_structural_template()
    models_dict = get_models()
    
    for pert_path, out_dir, prefix in PERTURBATIONS:
        logging.info('='*50)
        logging.info(f"[*] Starting Robustness Evaluation: {prefix.upper()} Perturbation")
        logging.info('='*50)
        
        # In a real environment, you would check if files exist. 
        # For script generation, we assume the dataset paths are valid placeholders.
        if not os.path.exists(CLEAN_DATASET_PATH) or not os.path.exists(pert_path) or not os.path.exists(LABELS_PATH):
            logging.warning(f"[!] Warning: Datasets not found for {prefix}. Skipping to next perturbation...")
            continue
            
        os.makedirs(out_dir, exist_ok=True)
        logging.info(f"[*] Loading datasets for {prefix}...")
        X_clean, X_pert, y = load_data(CLEAN_DATASET_PATH, pert_path, LABELS_PATH)
        
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

        all_observations = []
        all_fold_metrics = []
        statistical_summaries = []

        for name, base_model in models_dict.items():
            logging.info(f"    -> Evaluating {name} across {N_SPLITS}-Fold Stratified CV...")
            
            supports_shap = name in ["XGBoost", "LightGBM", "Random_Forest", "Decision_Tree", "Logistic_Regression"] or (
                name == "Naive_Bayes" and ENABLE_NB_KERNEL_SHAP
            )
            
            if supports_shap:
                oof_shap_clean = np.zeros_like(X_clean, dtype=np.float32)
                oof_shap_pert = np.zeros_like(X_pert, dtype=np.float32)

            oof_clean_preds = np.zeros(len(y), dtype=int)
            oof_pert_preds = np.zeros(len(y), dtype=int)
            model_fold_rows = []
            model_obs_rows = []
            last_fitted_model = None

            for fold, (train_idx, test_idx) in enumerate(skf.split(X_clean, y)):
                model = clone(base_model)
                X_train_clean, y_train = X_clean[train_idx], y[train_idx]
                X_test_clean, X_test_pert, y_test = X_clean[test_idx], X_pert[test_idx], y[test_idx]

                # Train strictly on Clean training split
                model.fit(X_train_clean, y_train)
                last_fitted_model = model

                # Inference on Clean and Perturbed test splits
                clean_preds = model.predict(X_test_clean)
                clean_probs = model.predict_proba(X_test_clean)[:, 1]
                pert_preds = model.predict(X_test_pert)
                pert_probs = model.predict_proba(X_test_pert)[:, 1]

                oof_clean_preds[test_idx] = clean_preds
                oof_pert_preds[test_idx] = pert_preds

                # Fold-level metrics for Wilcoxon Signed-Rank Test
                c_m = compute_metrics(y_test, clean_preds, clean_probs)
                p_m = compute_metrics(y_test, pert_preds, pert_probs)

                fold_row = {
                    "Model": name, "Fold": fold + 1,
                    "Clean_Accuracy": c_m["Accuracy"], "Pert_Accuracy": p_m["Accuracy"],
                    "Acc_Drop": c_m["Accuracy"] - p_m["Accuracy"],
                    "Clean_Precision": c_m["Precision"], "Pert_Precision": p_m["Precision"],
                    "Clean_Recall": c_m["Recall"], "Pert_Recall": p_m["Recall"],
                    "Clean_F1": c_m["F1"], "Pert_F1": p_m["F1"],
                    "Clean_AUC": c_m["AUC"], "Pert_AUC": p_m["AUC"],
                    "AUC_Drop": c_m["AUC"] - p_m["AUC"],
                }
                model_fold_rows.append(fold_row)
                all_fold_metrics.append(fold_row)

                # Sample-level observations for McNemar's Test & CM grouping
                for i, global_idx in enumerate(test_idx):
                    obs_row = {
                        "Fold_ID": fold + 1, "Model_Name": name,
                        "Global_Sample_Index": int(global_idx), "True_Label": int(y_test[i]),
                        "Clean_Prob": float(clean_probs[i]), "Clean_Pred": int(clean_preds[i]),
                        "Perturbed_Prob": float(pert_probs[i]), "Perturbed_Pred": int(pert_preds[i]),
                        "Clean_Correct": int(clean_preds[i] == y_test[i]),
                        "Perturbed_Correct": int(pert_preds[i] == y_test[i]),
                        "Clean_CM": get_cm_category(int(y_test[i]), int(clean_preds[i])),
                        "Perturbed_CM": get_cm_category(int(y_test[i]), int(pert_preds[i])),
                    }
                    model_obs_rows.append(obs_row)
                    all_observations.append(obs_row)

                # Out-of-fold SHAP computation
                if supports_shap:
                    s_clean, s_pert = compute_fold_shap(name, model, X_train_clean, X_test_clean, X_test_pert)
                    if s_clean is not None:
                        oof_shap_clean[test_idx] = s_clean
                        oof_shap_pert[test_idx] = s_pert

            # Statistical Tests
            stats_row = {"Model": name, **run_statistical_tests(pd.DataFrame(model_fold_rows), pd.DataFrame(model_obs_rows))}
            statistical_summaries.append(stats_row)

            # Visualizations
            if supports_shap:
                evaluate_and_archive_xai(
                    oof_shap_clean, oof_shap_pert, X_clean, X_pert, y,
                    oof_clean_preds, oof_pert_preds, template_bg, name, out_dir, prefix
                )
                plot_global_shap_comparison(oof_shap_clean, oof_shap_pert, name, out_dir, prefix, template_bg)
                plot_confusion_matrix_shap(oof_shap_pert, y, oof_pert_preds, name, out_dir, prefix, template_bg)
                plot_adversarial_flips_shap(
                    oof_shap_clean, oof_shap_pert, oof_clean_preds, oof_pert_preds, y, name, out_dir, prefix, template_bg
                )
            if name in ["Logistic_Regression", "Naive_Bayes", "Decision_Tree"] and last_fitted_model is not None:
                plot_intrinsic_whitebox(name, last_fitted_model, out_dir, prefix, template_bg)

        # Save CSV Logs for this perturbation
        obs_csv = os.path.join(out_dir, f"{prefix}_raw_kfold_observations.csv")
        fold_csv = os.path.join(out_dir, f"{prefix}_fold_level_metrics.csv")
        stats_csv = os.path.join(out_dir, f"{prefix}_robustness_statistical_summary.csv")

        pd.DataFrame(all_observations).to_csv(obs_csv, index=False)
        pd.DataFrame(all_fold_metrics).to_csv(fold_csv, index=False)
        stats_df = pd.DataFrame(statistical_summaries)
        stats_df.to_csv(stats_csv, index=False)
        
        print(f"\n[*] {prefix.upper()} evaluation complete. Logs and plots saved to {out_dir}/")

if __name__ == "__main__":
    main()
