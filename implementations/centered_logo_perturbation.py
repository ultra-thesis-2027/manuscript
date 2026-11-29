"""
Centered Logo Perturbation Dataset Generator.

Purpose:
    Generates a payload-preserving, decoder-verified centered logo perturbation dataset from clean Version 13 (69x69 module) QR codes. For each QR code, a transparent PNG logo is selected and iteratively scaled down from an initial bounding dimension (INITIAL_SIZE = 55) while preserving aspect ratio until `zxingcpp` confirms that the perturbed QR code remains decodable and matches the original payload.

Expected Inputs:
    - dataset/clean_qr_codes.pickle : Pickle file containing clean QR module arrays.
    - dataset/labels.pickle : Pickle file containing binary class labels (0/1).
    - logo/*.png : RGBA (4-channel) PNG logo images with an alpha transparency channel.

Generated Outputs:
    - dataset/logo_qr_codes.pickle : NumPy array of perturbed QR matrices saved in the original input `dtype`.
    - dataset/logo_dataset.csv : Per-sample log recording injected logo filename, applied bounding box width/height, affected module count, affected area percentage, and readability status.
"""

import os
import pickle
import random
from typing import List, Tuple
import cv2
import numpy as np
import pandas as pd
import zxingcpp

# Version 13 QR matrix dimension (69x69 modules) and total module count (4,761)
QR_SIZE = 69
TOTAL_MODULES = QR_SIZE * QR_SIZE

# Maximum initial bounding box dimension (in modules) before downward scaling
INITIAL_SIZE = 55

# Fixed seed for reproducible random logo selection across runs
RANDOM_SEED = 1

DATASET_PATH = 'dataset/clean_qr_codes.pickle'
LABELS_PATH = 'dataset/labels.pickle'
OUTPUT_PATH = 'dataset/1_logo_qr_codes.pickle'
CSV_OUTPUT_PATH = 'dataset/1_logo_dataset.csv'
LOGOS_DIR = 'logo'

def _to_uint8(qr_array: np.ndarray) -> np.ndarray:
    """Convert a QR module array into an 8-bit unsigned image array (`uint8`)

    Args:
        qr_array: 2D numeric array representing a QR code grid.

    Returns:
        2D `np.uint8` array scaled to `[0, 255]` if `qr_array.max() <= 1.0`.
    """
    return (qr_array * 255).astype(np.uint8) if qr_array.max() <= 1.0 else qr_array.astype(np.uint8)

def preprocess_and_decode(qr_array: np.ndarray, scale: int = 10, padding_modules: int = 4) -> list:
    """Upscale a QR matrix with a quiet zone and decode it via `zxingcpp`

    Args:
        qr_array: 2D NumPy array representing a single QR code.
        scale: Integer pixel multiplier per QR module (default `10`).
        padding_modules: White quiet-zone border width in modules (default `4`).

    Returns:
        List of decoded barcode objects returned by `zxingcpp.read_barcodes`.
    """
    img = _to_uint8(qr_array)
    img_scaled = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    padding = padding_modules * scale
    img_padded = cv2.copyMakeBorder(img_scaled, padding, padding, padding, padding, borderType=cv2.BORDER_CONSTANT, value=255,)
    return zxingcpp.read_barcodes(img_padded)

def is_readable(adv_qr_array: np.ndarray, original_qr_array: np.ndarray) -> bool:
    """Verify that a perturbed QR code decodes and preserves the original payload

    Args:
        adv_qr_array: Candidate perturbed QR module array
        original_qr_array: Clean reference QR module array

    Returns:
        `True` if both clean and perturbed QR codes decode and their decoded text payloads match; `False` otherwise.
    """
    adv_results = preprocess_and_decode(adv_qr_array)
    if not adv_results:
        return False

    orig_results = preprocess_and_decode(original_qr_array)
    if not orig_results:
        return False
    
    return adv_results[0].text == orig_results[0].text

def load_logos() -> List[Tuple[np.ndarray, str]]:
    """Load 4-channel (RGBA) PNG logo images from `LOGOS_DIR`

    Scans `LOGOS_DIR` in sorted filename order and retains `.png` files loaded with `cv2.IMREAD_UNCHANGED` that have 4 channels (BGR + alpha mask).

    Returns:
        List of `(logo_array, filename)` tuples.

    Raises:
        ValueError: If no valid 4-channel PNG logos are found in `LOGOS_DIR`.
    """
    print(f"Loading logos from '{LOGOS_DIR}/'...")
    logos = []
    for filename in sorted(os.listdir(LOGOS_DIR)):
        if not filename.lower().endswith('.png'):
            continue
        logo = cv2.imread(os.path.join(LOGOS_DIR, filename), cv2.IMREAD_UNCHANGED)
        if logo is not None and logo.shape[2] == 4:
            logos.append((logo, filename))
    if not logos:
        raise ValueError("No valid logos with transparency (alpha channel) found.")
    return logos

def get_starting_dimensions(logo_img: np.ndarray, max_dim: int) -> Tuple[int, int]:
    """Compute initial `(width, height)` scaled to `max_dim` while preserving aspect ratio

    Args:
        logo_img: Image array with shape `(height, width, ...)`.
        max_dim: Maximum allowed size along the dominant dimension.

    Returns:
        Tuple `(start_w, start_h)` of integer dimensions at least `1`.
    """
    h, w = logo_img.shape[:2]
    aspect_ratio = w / h
    
    if w >= h:
        start_w = max_dim
        start_h = max(1, int(round(max_dim / aspect_ratio)))
    else:
        start_h = max_dim
        start_w = max(1, int(round(max_dim * aspect_ratio)))
        
    return start_w, start_h

def overlay_logo(qr_array: np.ndarray, logo_img: np.ndarray, w: int, h: int) -> Tuple[np.ndarray, int]:
    """Overlay a resized, binarized, alpha-masked logo onto the center of a QR grid

    Resizes `logo_img` to `(w, h)`, thresholds grayscale intensity at `127` using the QR grid's light-module value (`1` or `255`), and writes only opaque pixels (`alpha > 127`) into the centered region of `qr_array`.

    Args:
        qr_array: 2D clean QR module matrix.
        logo_img: 4-channel RGBA logo image array.
        w: Target overlay width in modules.
        h: Target overlay height in modules.

    Returns:
        Tuple `(adv_qr, affected_modules)` containing the modified QR array and the count of opaque pixels applied within the grid bounds.
    """
    adv_qr = qr_array.copy()
    white_value = 1 if qr_array.max() <= 1.0 else 255

    # Resize logo to target bounding box and convert RGB channels to binary modules
    logo_resized = cv2.resize(logo_img, (w, h), interpolation=cv2.INTER_AREA)
    gray_logo = cv2.cvtColor(logo_resized[:, :, :3], cv2.COLOR_BGR2GRAY)
    _, binary_logo = cv2.threshold(gray_logo, 127, white_value, cv2.THRESH_BINARY)

    # Use alpha channel > 127 to identify opaque logo modules
    opaque_mask = logo_resized[:, :, 3] > 127

    # Compute centered coordinates on the QR_SIZE x QR_SIZE matrix and clip to bounds
    start_y, start_x = (QR_SIZE - h) // 2, (QR_SIZE - w) // 2
    y0, y1 = max(0, start_y), min(QR_SIZE, start_y + h)
    x0, x1 = max(0, start_x), min(QR_SIZE, start_x + w)
    
    ly0, lx0 = y0 - start_y, x0 - start_x
    ly1, lx1 = ly0 + (y1 - y0), lx0 + (x1 - x0)

    region_mask = opaque_mask[ly0:ly1, lx0:lx1]
    region = adv_qr[y0:y1, x0:x1]
    region[region_mask] = binary_logo[ly0:ly1, lx0:lx1][region_mask]

    return adv_qr, int(np.count_nonzero(region_mask))

def generate_adversarial_dataset():
    """Generate decoder-validated centered logo QR codes and save pickle/CSV logs

    For each sample in `DATASET_PATH`, selects a random logo, searches downward from `INITIAL_SIZE` until `is_readable` succeeds, or falls back to the original QR code if no valid size decodes with the original payload.
    """
    random.seed(RANDOM_SEED)

    print(f"Loading original dataset from {DATASET_PATH}...")
    with open(DATASET_PATH, 'rb') as f:
        qr_codes = pickle.load(f)
    with open(LABELS_PATH, 'rb') as f:
        labels = pickle.load(f)

    original_dtype = qr_codes.dtype
    logos = load_logos()
    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    results = []
    adversarial_qrs = []
    success_count, fallback_count = 0, 0
    total_codes = len(qr_codes)

    print(f"Processing {total_codes} QRs: Linear downward search from {INITIAL_SIZE}x{INITIAL_SIZE} maximum bounding box.")

    for i, (qr, label) in enumerate(zip(qr_codes, labels)):
        logo_img, logo_filename = random.choice(logos)

        current_w, current_h = get_starting_dimensions(logo_img, INITIAL_SIZE)
        aspect_ratio = logo_img.shape[1] / logo_img.shape[0]

        best_qr = None
        applied_w, applied_h, affected_modules = 0, 0, 0

        # Iteratively shrink logo dimensions until payload decodability is verified
        while current_w >= 1 and current_h >= 1:
            adv_qr, current_affected = overlay_logo(qr, logo_img, current_w, current_h)
            readable = is_readable(adv_qr, qr)

            if readable:
                best_qr = adv_qr
                applied_w, applied_h = current_w, current_h
                affected_modules = current_affected
                success_count += 1
                print(f"QR {i}: Success with {logo_filename} at {current_w}x{current_h} ({current_affected} modules affected)")
                break

            # Step down the longer dimension and recompute the minor dimension
            if current_w >= current_h:
                current_w -= 1
                current_h = max(1, int(round(current_w / aspect_ratio)))
            else:
                current_h -= 1
                current_w = max(1, int(round(current_h * aspect_ratio)))

        # Record fallback if no logo size preserved payload readability
        if best_qr is None:
            best_qr = qr
            readable = is_readable(best_qr, qr)
            fallback_count += 1
            logo_filename = "NONE_FALLBACK"
            print(f"QR {i}: Failed all sizes. Falling back to original.")

        adversarial_qrs.append(best_qr)

        results.append({
            'Index': i,
            'Label': "Phishing" if label == 1 else "Benign",
            'Logo_Injected': logo_filename,
            'Bounding_W': applied_w,
            'Bounding_H': applied_h,
            'Affected_Modules': affected_modules,
            'Affected_Area_Percent': round((affected_modules / TOTAL_MODULES) * 100, 4),
            'Is_Readable': readable,
        })

    print("\nSaving adversarial datasets...")
    adv_dataset = np.array(adversarial_qrs, dtype=original_dtype)
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(adv_dataset, f)

    df = pd.DataFrame(results)
    df.to_csv(CSV_OUTPUT_PATH, index=False)

    print("\n--- Summary ---")
    print(f"Original Dataset Size: {total_codes}")
    print(f"Output Dataset Size: {adv_dataset.shape}")
    print(f"Successful Logos Injected: {success_count} ({(success_count / total_codes) * 100:.2f}%)")
    print(f"Fallback to Original: {fallback_count} ({(fallback_count / total_codes) * 100:.2f}%)")
    print(f"CSV log saved to: {CSV_OUTPUT_PATH}")

if __name__ == "__main__":
    generate_adversarial_dataset()
