"""
Codeword-Based Random Noise Perturbation Dataset Generator

Purpose:
    Generates a codeword-level noise perturbation dataset from clean Version 13 (69x69 module) QR codes by masking out fixed structural/function regions, grouping remaining candidate modules into 8-bit codewords along a standard QR traversal path, distributing codeword flips across four block buckets, inverting module values, and logging `zxingcpp` readability status.

Expected Inputs:
    - dataset/clean_qr_codes.pickle : Pickle file containing clean 2D QR module arrays.
    - dataset/labels.pickle : Pickle file containing binary class labels (0/1).

Generated Outputs:
    - dataset/noise_qr_codes.pickle : NumPy array of perturbed QR matrices saved in the original input `dtype`.
    - dataset/noise_dataset.csv : Per-sample CSV log recording sample index, label string, blocks flipped (`MAX_THEORETICAL_BLOCKS`), total modules flipped (`Blocks_Destroyed * CODEWORD_SIZE`), and readability status.
"""

import csv
import pickle
import cv2
import numpy as np
import zxingcpp

# Input and output paths for clean inputs and codeword-perturbed artifacts
DATASET_PATH = 'dataset/clean_qr_codes.pickle'
LABELS_PATH = 'dataset/labels.pickle'
OUTPUT_PATH = 'dataset/1_noise_qr_codes.pickle'
CSV_OUTPUT_PATH = 'dataset/1_noise_dataset.csv'

# Version 13 QR grid size (69x69 modules), 8-bit codeword length, block flip budget, and seed
QR_SIZE = 69
CODEWORD_SIZE = 8
MAX_THEORETICAL_BLOCKS = 52
SEED = 42

def _to_uint8(qr_array: np.ndarray) -> np.ndarray:
    """Convert a QR module array into an 8-bit unsigned image array (`uint8`)

    Args:
        qr_array: 2D numeric array representing a QR module grid.

    Returns:
        2D `np.uint8` array scaled to `[0, 255]` if `qr_array.max() <= 1.0`.
    """
    return (qr_array * 255).astype(np.uint8) if qr_array.max() <= 1.0 else qr_array.astype(np.uint8)

def preprocess_and_decode(qr_array: np.ndarray, scale: int = 10, padding_modules: int = 4) -> list:
    """Upscale a QR matrix with nearest-neighbor resampling, add quiet zone, and decode

    Args:
        qr_array: 2D NumPy array representing a single QR code.
        scale: Integer pixel multiplier per QR module (default `10`).
        padding_modules: Quiet-zone border width in modules on each side (default `4` per standard QR quiet-zone practice).

    Returns:
        List of decoded barcode result objects returned by `zxingcpp.read_barcodes`.
    """
    img = _to_uint8(qr_array)
    img_scaled = cv2.resize(
        img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST
    )
    padding = padding_modules * scale
    img_padded = cv2.copyMakeBorder(
        img_scaled, padding, padding, padding, padding,
        borderType=cv2.BORDER_CONSTANT, value=255,
    )
    return zxingcpp.read_barcodes(img_padded)

def is_readable(qr_array: np.ndarray) -> bool:
    """Return `True` if `zxingcpp` successfully decodes at least one barcode from `qr_array`

    Args:
        qr_array: 2D NumPy array representing a QR code matrix.

    Returns:
        Boolean readability indicator.
    """
    return len(preprocess_and_decode(qr_array)) > 0

def create_v13_mask() -> np.ndarray:
    """Build a boolean vulnerability mask for a Version 13 (`69x69`) QR code

    Sets fixed structural and function regions to `False` so candidate noise sampling avoids finder patterns, timing lines (row 6 and column 6), Version 13 alignment pattern 5x5 windows centered at `{6, 34, 62}` (excluding corner finder overlaps), version info blocks, and format info strips, leaving non-masked positions as `True`.

    Returns:
        Boolean NumPy array of shape `(QR_SIZE, QR_SIZE)` where `True` marks mutable candidate modules.
    """
    mask = np.ones((QR_SIZE, QR_SIZE), dtype=bool)

    # Mask out the three corner 8x8 finder/separator regions
    mask[0:8, 0:8] = False
    mask[0:8, 61:69] = False
    mask[61:69, 0:8] = False

    # Mask out horizontal and vertical timing pattern lines
    mask[6, :] = False
    mask[:, 6] = False

    # Mask out 5x5 alignment pattern centers at Version 13 grid coordinates
    for r in [6, 34, 62]:
        for c in [6, 34, 62]:
            if (r < 10 and c < 10) or (r < 10 and c > 55) or (r > 55 and c < 10):
                continue
            mask[r - 2:r + 3, c - 2:c + 3] = False 

    # Mask out version and format information module regions
    mask[0:6, 58:61] = False
    mask[58:61, 0:6] = False
    mask[8, 0:9] = False
    mask[0:9, 8] = False
    mask[8, 61:69] = False
    mask[61:69, 8] = False

    return mask

def get_actual_qr_codewords(vulnerability_mask: np.ndarray, qr_size: int = 69) -> list:
    """Group mutable mask coordinates into 8-module codewords along a QR column-pair traversal

    Traverses pairs of columns from right to left (`col` down to `1`, skipping the vertical timing column `col == 6`), alternating upward and downward passes, and packs every `8` unmasked `(row, col)` coordinates into a codeword array. Any trailing partial group with fewer than `8` modules is discarded.

    Args:
        vulnerability_mask: Boolean 2D array marking eligible module positions.
        qr_size: Square dimension of the QR matrix (default `69`).

    Returns:
        List of NumPy coordinate arrays, each of shape `(8, 2)` containing `(row, col)` index pairs.
    """
    codewords = []
    current_codeword = []

    col = qr_size - 1
    upward = True

    while col > 0:
        # Skip vertical timing pattern column
        if col == 6:
            col -= 1

        row_range = range(qr_size - 1, -1, -1) if upward else range(0, qr_size)

        for row in row_range:
            for c in (col, col - 1):
                if vulnerability_mask[row, c]:
                    current_codeword.append((row, c))
                    if len(current_codeword) == 8:
                        codewords.append(current_codeword)
                        current_codeword = []

        upward = not upward
        col -= 2

    return [np.array(cw) for cw in codewords]

def generate_max_codeword_noise_dataset():
    """Generate codeword-perturbed QR matrices, check readability, and save outputs

    Precomputes the Version 13 vulnerability mask and codewords, assigns codewords ound-robin into four block groups (`0..3`), samples a balanced quota of codewords per block (`MAX_THEORETICAL_BLOCKS`), inverts their module values, checks readability via `is_readable`, and writes `dataset/noise_qr_codes.pickle` and `dataset/noise_dataset.csv`.
    """
    print(f"[*] Loading dataset from {DATASET_PATH}...")
    with open(DATASET_PATH, 'rb') as f:
        qr_codes = pickle.load(f)
    with open(LABELS_PATH, 'rb') as f:
        labels = pickle.load(f)

    original_dtype = qr_codes.dtype
    pixel_max = 1.0 if qr_codes.max() <= 1.0 else 255.0
    total_codes = len(qr_codes)

    print("[*] Precomputing vulnerability mask and de-interleaving codewords...")
    vulnerability_mask = create_v13_mask()
    virtual_codewords = get_actual_qr_codewords(vulnerability_mask, QR_SIZE)

    # Distribute codewords across 4 block buckets using round-robin indexing
    rs_blocks = {0: [], 1: [], 2: [], 3: []}
    for i, cw in enumerate(virtual_codewords):
        rs_blocks[i % 4].append(cw)

    # Allocate MAX_THEORETICAL_BLOCKS evenly across the 4 buckets with remainder distribution
    flips_per_block = [MAX_THEORETICAL_BLOCKS // 4] * 4
    for b in range(MAX_THEORETICAL_BLOCKS % 4):
        flips_per_block[b] += 1

    adversarial_qrs = []

    print(f"[*] Injecting noise at fixed {MAX_THEORETICAL_BLOCKS} blocks...")
    with open(CSV_OUTPUT_PATH, mode='w', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['Index', 'Label', 'Blocks_Destroyed', 'Total_Modules_Flipped', 'Is_Readable'])

        for i, (qr, label) in enumerate(zip(qr_codes, labels)):
            np.random.seed(SEED + i) 
            if i == 0 or (i + 1) % 50 == 0:
                print(f"    -> Processing QR code {i + 1}/{total_codes}...")

            label_str = "Phishing" if label == 1 else "Benign"
            adv_qr = qr.copy()

            # Sample codewords without replacement within each block bucket
            selected_codewords = []
            for b in range(4):
                if flips_per_block[b] > 0:
                    idx = np.random.choice(len(rs_blocks[b]), flips_per_block[b], replace=False)
                    selected_codewords.extend([rs_blocks[b][j] for j in idx])

            # Invert module values at all selected codeword coordinates
            if selected_codewords:
                noise_coords = np.vstack(selected_codewords)
                adv_qr[noise_coords[:, 0], noise_coords[:, 1]] = (
                    pixel_max - adv_qr[noise_coords[:, 0], noise_coords[:, 1]]
                )

            readable = is_readable(adv_qr)
            adversarial_qrs.append(adv_qr)
            csv_writer.writerow([
                i,
                label_str,
                MAX_THEORETICAL_BLOCKS,
                MAX_THEORETICAL_BLOCKS * CODEWORD_SIZE,
                readable,
            ])

    print(f"[*] Saving adversarial dataset to {OUTPUT_PATH}...")
    adv_dataset = np.array(adversarial_qrs, dtype=original_dtype)
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(adv_dataset, f)
    print("[*] Process complete!")

if __name__ == "__main__":
    generate_max_codeword_noise_dataset()
