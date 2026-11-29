"""
QR Code Dataset Verification and Metadata Extraction

Purpose:
    This script validates the clean QR code dataset and extracts structural QR specification metadata (grid size, Error Correction Level, data mask pattern, and encoding mode) alongside digital decoding status ("Is_Readable" and decoded payload) before downstream perturbation or model training experiments. In the study, QR codes are evaluated on a Version 13 (69x69 module) grid with Error Correction Level L, distinguishing benign (0) and phishing (1) samples.

Expected Inputs:
    - dataset/clean_qr_codes.pickle : Pickle file containing a sequence/array of 2D QR module matrices.
    - dataset/labels.pickle : Pickle file containing binary class labels aligned with `clean_qr_codes.pickle` (typically 0 = Benign, 1 = Phishing).

Generated Outputs:
    - output/dataset.csv : Tabular summary containing sample index, class label, readability status, extracted QR structural fields, and decoded payload.
"""

import pickle
from enum import Enum
from typing import Any, Dict
import cv2
import numpy as np
import pandas as pd
import zxingcpp

# Standard QR format information XOR mask bitstring used to unmask error correction level (2 bits) and data mask pattern index (3 bits) after decoding format bits from the matrix (ref: https://www.thonky.com/qr-code-tutorial/format-version-information#:~:text=The%20format%20string%20is,explained%20in%20detail%20below.)
FORMAT_INFO_MASK = "101010000010010"

# Standard 8 QR data mask pattern predicates indexed by mask ID (0 through 7), evaluated at (row, col) module coordinates
_MASK_FORMULAS = [
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
]

class ErrorCorrectionLevel(Enum):
    """Maps 2-bit unmasked QR error correction indicators to human-readable levels"""

    M = ("00", "Level M (15%)")
    L = ("01", "Level L (7%)")
    H = ("10", "Level H (30%)")
    Q = ("11", "Level Q (25%)")
    UNKNOWN = ("UNKNOWN", "UNKNOWN")

class EncodingMode(Enum):
    """Maps 4-bit QR mode indicator bits to standard data encoding modes"""
    
    NUMERIC = ("0001", "Numeric Mode")
    ALPHANUMERIC = ("0010", "Alphanumeric Mode")
    BYTE = ("0100", "Byte/Binary Mode")
    KANJI = ("1000", "Kanji Mode")
    UNKNOWN = ("UNKNOWN", "UNKNOWN")

def _lookup(enum_cls, bits: str) -> Enum:
    """Look up an enum member whose first value tuple entry matches `bits`

    Args:
        enum_cls: Enum class (`ErrorCorrectionLevel` or `EncodingMode`) to search.
        bits: Bitstring representation (e.g., `"01"` or `"0100"`).

    Returns:
        Matching enum member, or `enum_cls.UNKNOWN` if no match is found.
    """
    return next((member for member in enum_cls if member.value[0] == bits), enum_cls.UNKNOWN)

def _to_uint8(qr_array: np.ndarray) -> np.ndarray:
    """Convert a numeric QR matrix into an 8-bit unsigned image array (`uint8`)

    Normalized arrays in `[0.0, 1.0]` are scaled to `[0, 255]`; arrays with values above `1.0` are cast directly to `np.uint8`.

    Args:
        qr_array: 2D NumPy array representing a QR module grid.

    Returns:
        2D `np.uint8` array suitable for OpenCV image operations.
    """
    return (qr_array * 255).astype(np.uint8) if qr_array.max() <= 1.0 else qr_array.astype(np.uint8)

def apply_mask(row: int, col: int, mask_pattern: int) -> bool:
    """Evaluate whether a QR mask formula applies at module coordinate `(row, col)`.

    Args:
        row: Zero-based module row index in the QR matrix.
        col: Zero-based module column index in the QR matrix.
        mask_pattern: Integer mask pattern ID in the range `0..7`.

    Returns:
        Boolean indicator from the corresponding QR mask formula.
    """
    return _MASK_FORMULAS[mask_pattern](row, col)

def preprocess_and_decode(qr_array: np.ndarray, scale: int = 10, padding_modules: int = 4) -> list:
    """Upscale a QR module grid with quiet-zone padding and decode via `zxingcpp`

    Barcode scanners typically require a light quiet zone around the QR code and sufficient pixel resolution to detect finder patterns reliably. Nearest-neighbor interpolation (`cv2.INTER_NEAREST`) preserves sharp module edges without introducing anti-aliasing blur.

    Args:
        qr_array: 2D NumPy array representing a single QR code matrix.
        scale: Integer upscaling factor applied per module (default `10`).
        padding_modules: Quiet-zone border width in modules on each side (default `4`, matching QR specification quiet-zone guidance).

    Returns:
        List of decoded barcode result objects returned by `zxingcpp.read_barcodes`. An empty list indicates decoding failed.
    """

    # Convert module matrix to 8-bit grayscale image values
    img = _to_uint8(qr_array)

    # Upscale using nearest-neighbor interpolation
    img_scaled = cv2.resize(
        img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST
    )

    # Add white (255) quiet-zone padding around all four sides
    padding = padding_modules * scale
    img_padded = cv2.copyMakeBorder(img_scaled, padding, padding, padding, padding, borderType=cv2.BORDER_CONSTANT, value=255,)
    return zxingcpp.read_barcodes(img_padded)

def extract_metadata(qr_array: np.ndarray) -> Dict[str, Any]:
    """Extract structural QR metadata from a 2D QR module matrix

    Reads the grid dimension, extracts and unmasks format bits to recover the error correction level and mask pattern ID, and reads mode indicator bits using the recovered mask pattern. If parsing encounters an error or an unexpected matrix shape, default `"UNKNOWN"` values are preserved and an error message is printed.

    Args:
        qr_array: Square 2D NumPy array representing a QR code module grid.

    Returns:
        Dictionary containing `QR_Size`, `EC_Level`, `EC_Bits`, `Mask_Pattern`, `Mask_Bits`, `Encoding_Mode`, and `Encoding_Bits`.
    """
    metadata = {
        "QR_Size": None,
        "EC_Level": "UNKNOWN",
        "EC_Bits": "UNKNOWN",
        "Mask_Pattern": "UNKNOWN",
        "Mask_Bits": "UNKNOWN",
        "Encoding_Mode": "UNKNOWN",
        "Encoding_Bits": "UNKNOWN",
    }

    try:
        size = qr_array.shape[0]
        metadata["QR_Size"] = size

        # Binarize grayscale/float array into {0, 1} module values
        matrix = (_to_uint8(qr_array) > 127).astype(int)

        # Normalize polarity if top-left corner is 0 rather than 1
        if matrix[0, 0] == 0:
            matrix = 1 - matrix

        # Collect 15 format bits along vertical and horizontal timing/format strips
        format_bits = "".join(str(matrix[r, 8]) for r in range(size - 1, size - 8, -1))
        format_bits += "".join(str(matrix[8, c]) for c in range(size - 8, size))

        # XOR with FORMAT_INFO_MASK to recover unmasked error correction & mask bits
        unmasked = "".join(str(int(a) ^ int(b)) for a, b in zip(format_bits, FORMAT_INFO_MASK))

        ec_bits, mask_bits = unmasked[0:2], unmasked[2:5]
        mask_pattern = int(mask_bits, 2)

        ec_level = _lookup(ErrorCorrectionLevel, ec_bits)
        metadata.update(EC_Level=ec_level.value[1], EC_Bits=ec_bits, Mask_Pattern=str(mask_pattern), Mask_Bits=mask_bits)

        # Read 4 mode indicator bits and XOR with the active mask pattern
        mode_coords = [(size - 1, size - 1), (size - 1, size - 2), (size - 2, size - 1), (size - 2, size - 2)]
        mode_bits = "".join(str(int(matrix[r, c]) ^ apply_mask(r, c, mask_pattern)) for r, c in mode_coords)

        encoding_mode = _lookup(EncodingMode, mode_bits)
        metadata.update(Encoding_Bits=mode_bits, Encoding_Mode=encoding_mode.value[1])

    except Exception as e:
        print(f"Metadata extraction failed (shape={qr_array.shape}): {e}")

    return metadata

def process_and_extract_qrs():
    """Load clean QR codes and labels, verify decodability, and export `output/dataset.csv`

    Iterates through all samples in `dataset/clean_qr_codes.pickle` paired with `dataset/labels.pickle`, extracts structural metadata and decoded payloads, prints periodic progress and summary counts, and saves the resulting table to `dataset/dataset.csv`.
    """
    print("Loading datasets...")
    with open('dataset/clean_qr_codes.pickle', 'rb') as f:
        qr_codes = pickle.load(f)
    with open('dataset/labels.pickle', 'rb') as f:
        labels = pickle.load(f)

    total_codes = len(qr_codes)
    print(f"Processing {total_codes} QR codes...")

    results = []
    for i, (qr_array, label) in enumerate(zip(qr_codes, labels)):
        metadata = extract_metadata(qr_array)
        decoded = preprocess_and_decode(qr_array)
        content, readable = (decoded[0].text, True) if decoded else ("UNREADABLE", False)

        results.append({
            'Index': i,
            'Label': "Phishing" if label == 1 else "Benign",
            'Is_Readable': readable,
            'QR_Size': metadata['QR_Size'],
            'EC_Bits': metadata['EC_Bits'],
            'EC_Level': metadata['EC_Level'],
            'Mask_Bits': metadata['Mask_Bits'],
            'Mask_Pattern': metadata['Mask_Pattern'],
            'Encoding_Bits': metadata['Encoding_Bits'],
            'Encoding_Mode': metadata['Encoding_Mode'],
            'Payload': content,
        })
        
        # Print progress every 100 samples so long batch runs stay transparent
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{total_codes}...")

    df = pd.DataFrame(results)
    output_file = 'dataset/1_dataset.csv'
    df.to_csv(output_file, index=False)

    readable_count = df['Is_Readable'].sum()
    print(f"\nExtraction Complete!")
    print(f"Total QR Codes Scanned: {total_codes}")
    print(f"Successfully Read: {readable_count} ({(readable_count / total_codes) * 100:.2f}%)")
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    process_and_extract_qrs()
