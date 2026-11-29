import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
from scipy.ndimage import maximum_filter

QR_SIZE = 69


def get_spatial_masks(X_clean_2d: np.ndarray, X_pert_2d: np.ndarray, template_bg: np.ndarray):
    """
    Builds three complementary 69x69 boolean masks per sample:
    1. exact_flip_mask: Exact QR modules inverted by the perturbation (|X_pert - X_clean| > 0.5).
    2. footprint_mask: 3x3 dilated perturbation footprint (captures the full contiguous central
       logo box including matching pixels, plus the local receptive field around flipped codewords).
    3. struct_mask: Fixed Version 13 QR finder, timing, and alignment black modules (template_bg == 0).
    """
    exact_flip_mask = np.abs(X_pert_2d - X_clean_2d) > 0.5
    footprint_mask = maximum_filter(exact_flip_mask, size=(1, 3, 3))
    struct_mask = (template_bg < 0.5)[None, :, :]  # Broadcastable (1, 69, 69)
    return exact_flip_mask, footprint_mask, struct_mask


def _compute_rma_percentage(attr_maps: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Computes Relevance Mass Accuracy (RMA) / Attribution Share (%) per sample:
    Percentage of a sample's total absolute attribution mass falling inside the boolean mask.
    """
    abs_attr = np.abs(attr_maps).astype(np.float64)
    total_mass = np.sum(abs_attr, axis=(1, 2)) + 1e-12
    region_mass = np.sum(abs_attr * mask, axis=(1, 2))
    return (region_mass / total_mass) * 100.0


def evaluate_and_archive_xai(
    attr_clean: np.ndarray,
    attr_pert: np.ndarray,
    X_clean: np.ndarray,
    X_pert: np.ndarray,
    y_true: np.ndarray,
    clean_preds: np.ndarray,
    pert_preds: np.ndarray,
    template_bg: np.ndarray,
    model_name: str,
    output_dir: str,
    prefix: str,
    save_npz_archive: bool = True,
):
    """
    1. Archives compressed float16 Out-of-Fold XAI maps (.npz) so you never need to retrain
       models to run future XAI experiments.
    2. Computes sample-level and subgroup-stratified Relevance Mass Accuracy (RMA) attribution
       hijacking metrics across Exact Flipped Modules, 3x3 Perturbation Footprint, and QR
       Structural Finder/Alignment patterns.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Reshape flattened (N, 4761) arrays (from Classical ML) to (N, 69, 69)
    a_clean = np.abs(attr_clean).reshape(-1, QR_SIZE, QR_SIZE)
    a_pert = np.abs(attr_pert).reshape(-1, QR_SIZE, QR_SIZE)
    Xc_2d = X_clean.reshape(-1, QR_SIZE, QR_SIZE)
    Xp_2d = X_pert.reshape(-1, QR_SIZE, QR_SIZE)

    # 1. Save compressed OOF XAI archive (.npz) in float16 (~85 MB) for instant future re-analysis
    if save_npz_archive:
        npz_path = os.path.join(output_dir, f"{prefix}_{model_name}_oof_xai_archive.npz")
        np.savez_compressed(
            npz_path,
            attr_clean=a_clean.astype(np.float16),
            attr_pert=a_pert.astype(np.float16),
            clean_preds=clean_preds.astype(np.int8),
            pert_preds=pert_preds.astype(np.int8),
            y_true=y_true.astype(np.int8),
        )

    # 2. Construct spatial masks
    exact_mask, footprint_mask, struct_mask = get_spatial_masks(Xc_2d, Xp_2d, template_bg)

    # 3. Compute per-sample Attribution Share (%) before and after perturbation
    clean_exact_pct = _compute_rma_percentage(a_clean, exact_mask)
    pert_exact_pct = _compute_rma_percentage(a_pert, exact_mask)
    delta_exact_pct = pert_exact_pct - clean_exact_pct

    clean_foot_pct = _compute_rma_percentage(a_clean, footprint_mask)
    pert_foot_pct = _compute_rma_percentage(a_pert, footprint_mask)
    delta_foot_pct = pert_foot_pct - clean_foot_pct

    clean_struct_pct = _compute_rma_percentage(a_clean, struct_mask)
    pert_struct_pct = _compute_rma_percentage(a_pert, struct_mask)
    delta_struct_pct = pert_struct_pct - clean_struct_pct

    # Baseline area coverage (%) of the masks for Enrichment Ratio calculation
    exact_area_pct = np.mean(exact_mask, axis=(1, 2)) * 100.0
    foot_area_pct = np.mean(footprint_mask, axis=(1, 2)) * 100.0

    # Define diagnostic subgroups
    flip_mask = (clean_preds == y_true) & (pert_preds != y_true)
    robust_mask = (clean_preds == y_true) & (pert_preds == y_true)
    fn_evasion_mask = (y_true == 1) & (clean_preds == 1) & (pert_preds == 0)
    fp_false_alarm_mask = (y_true == 0) & (clean_preds == 0) & (pert_preds == 1)

    subgroups = [
        ("All_Samples", np.ones(len(y_true), dtype=bool)),
        ("Adversarial_Flips (Clean_Right -> Pert_Wrong)", flip_mask),
        ("Robust_Correct (Clean_Right -> Pert_Right)", robust_mask),
        ("Phishing_Evaded (TP -> FN)", fn_evasion_mask),
        ("Benign_False_Alarm (TN -> FP)", fp_false_alarm_mask),
    ]

    summary_rows = []
    for subgroup_name, mask_bool in subgroups:
        n_sub = int(np.sum(mask_bool))
        if n_sub == 0:
            continue

        c_foot = clean_foot_pct[mask_bool]
        p_foot = pert_foot_pct[mask_bool]
        d_foot = delta_foot_pct[mask_bool]

        c_exact = clean_exact_pct[mask_bool]
        p_exact = pert_exact_pct[mask_bool]
        d_exact = delta_exact_pct[mask_bool]

        c_struct = clean_struct_pct[mask_bool]
        p_struct = pert_struct_pct[mask_bool]
        d_struct = delta_struct_pct[mask_bool]

        # Paired Wilcoxon test on whether attribution inside the perturbation footprint increased
        if n_sub >= 10 and not np.allclose(c_foot, p_foot):
            _, w_p = wilcoxon(p_foot, c_foot, zero_method='zsplit', alternative='two-sided')
            w_p = float(w_p)
        else:
            w_p = 1.0

        mean_foot_area = float(np.mean(foot_area_pct[mask_bool]))
        enrichment_ratio = float(np.mean(p_foot)) / max(mean_foot_area, 1e-9)

        summary_rows.append({
            "Perturbation": prefix,
            "Model": model_name,
            "Subgroup": subgroup_name,
            "Sample_Count (n)": n_sub,
            "Pert_Footprint_Area_Pct": mean_foot_area,
            "Clean_Footprint_Attr_Pct": float(np.mean(c_foot)),
            "Pert_Footprint_Attr_Pct": float(np.mean(p_foot)),
            "Hijacked_Footprint_Shift_Pct (Pert - Clean)": float(np.mean(d_foot)),
            "Footprint_Enrichment_Ratio": enrichment_ratio,
            "Wilcoxon_Hijack_p": w_p,
            "Clean_Exact_Module_Attr_Pct": float(np.mean(c_exact)),
            "Pert_Exact_Module_Attr_Pct": float(np.mean(p_exact)),
            "Hijacked_Exact_Module_Shift_Pct": float(np.mean(d_exact)),
            "Clean_Structural_Attr_Pct": float(np.mean(c_struct)),
            "Pert_Structural_Attr_Pct": float(np.mean(p_struct)),
            "Structural_Attr_Drain_Pct (Pert - Clean)": float(np.mean(d_struct)),
        })

    # Test if fooled samples experienced significantly more attribution hijacking than robust samples
    if np.sum(flip_mask) >= 5 and np.sum(robust_mask) >= 5:
        _, mw_p = mannwhitneyu(delta_foot_pct[flip_mask], delta_foot_pct[robust_mask], alternative='two-sided')
        flip_vs_robust_p = float(mw_p)
    else:
        flip_vs_robust_p = 1.0

    summary_df = pd.DataFrame(summary_rows)
    summary_df["MannWhitney_Flips_vs_Robust_Hijack_p"] = flip_vs_robust_p

    csv_path = os.path.join(output_dir, f"{prefix}_{model_name}_quantitative_xai_metrics.csv")
    summary_df.to_csv(csv_path, index=False)
    return summary_df
