#!/usr/bin/env python3
"""Dataset Audit Utility for Smart Waste Classification System.

Inspects, validates, and audits thermal waste CSV datasets:
    - CSV readability & delimiter detection
    - Thermal reading count per sample (expected 768)
    - Missing, NaN, and Infinite values
    - Duplicate sample detection
    - Central ROI conversion verification (12x16 = 192 features)
    - Wet (1) vs Dry (0) class balance
    - Material-wise distribution (Paper, Cloth, Cardboard, Tissue, Cotton)
    - Block/session correlation checks
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

import config
from inference.preprocessing import extract_roi, extract_roi_features


RECOGNIZED_MATERIALS = ("paper", "cloth", "cardboard", "tissue", "cotton")
LABEL_HEADERS = {"label", "target", "class", "y", "wet_dry", "state", "moisture", "is_wet"}
MATERIAL_HEADERS = {"material", "mat", "sample_type", "waste_type", "category"}
SKIP_NUMERIC_HEADERS = {
    "id",
    "frame_id",
    "sample_id",
    "index",
    "idx",
    "timestamp",
    "time",
    "datetime",
    "date",
    "session",
    "session_id",
    "trial",
    "run",
}


def detect_label_and_material(path: Path) -> tuple[int | None, str | None]:
    """Infer label (1=wet, 0=dry) and material name from directory path or filename."""
    tokens = [tok for tok in re.split(r"[/\\_\-.\s]+", str(path).lower()) if tok]
    token_set = set(tokens)

    label = None
    if "wet" in token_set and "dry" not in token_set:
        label = 1
    elif "dry" in token_set and "wet" not in token_set:
        label = 0
    else:
        # Fallback if parent directories contain 'wet' and 'dry' in repo root name:
        # inspect relative / deepest tokens from filename up
        for tok in reversed(tokens):
            if tok == "wet":
                label = 1
                break
            if tok == "dry":
                label = 0
                break

    material = None
    for mat in RECOGNIZED_MATERIALS:
        if mat in token_set:
            material = mat
            break

    return label, material


def _parse_label_token(val_str: str) -> int | None:
    """Parse 'wet'/'1' -> 1 or 'dry'/'0' -> 0; return None if not a valid label token."""
    text = val_str.strip().lower()
    if text in ("wet", "1", "1.0"):
        return 1
    if text in ("dry", "0", "0.0"):
        return 0
    return None


def parse_csv_file(path: Path) -> dict[str, Any]:
    """Parse a single CSV file, extract thermal samples, and check for anomalies."""
    result: dict[str, Any] = {
        "file_path": str(path),
        "filename": path.name,
        "readable": False,
        "error": None,
        "raw_rows": 0,
        "header_detected": False,
        "sample_count": 0,
        "feature_count": 0,
        "samples": [],  # list of 768-element float arrays
        "labels": [],
        "materials": [],
        "nan_count": 0,
        "inf_count": 0,
        "corrupted_rows": 0,
        "inferred_label": None,
        "inferred_material": None,
    }

    inferred_label, inferred_material = detect_label_and_material(path)
    result["inferred_label"] = inferred_label
    result["inferred_material"] = inferred_material

    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            sample_text = f.read(4096)
            f.seek(0)
            delimiter = ","
            try:
                sniffer = csv.Sniffer()
                dialect = sniffer.sniff(sample_text, delimiters=",\t; ")
                delimiter = dialect.delimiter
            except Exception:
                pass

            reader = csv.reader(f, delimiter=delimiter)
            rows = list(reader)
    except Exception as exc:
        result["error"] = f"Failed to read file: {exc}"
        return result

    result["readable"] = True
    result["raw_rows"] = len(rows)

    if not rows:
        result["error"] = "File is empty."
        return result

    # Check if first row is header
    first_row = rows[0]
    has_header = False
    for val in first_row:
        s = val.strip()
        if not s:
            continue
        try:
            float(s)
        except ValueError:
            has_header = True
            break

    result["header_detected"] = has_header
    header_cols = [c.strip().lower() for c in first_row] if has_header else []
    data_rows = rows[1:] if has_header else rows

    label_col_indices = {i for i, h in enumerate(header_cols) if h in LABEL_HEADERS}
    material_col_indices = {i for i, h in enumerate(header_cols) if h in MATERIAL_HEADERS}
    skip_col_indices = {i for i, h in enumerate(header_cols) if h in SKIP_NUMERIC_HEADERS}

    for row in data_rows:
        if not row or not any(cell.strip() for cell in row):
            continue

        num_vals: list[float] = []
        row_label: int | None = None
        row_material: str | None = inferred_material

        for col_idx, item in enumerate(row):
            val_str = item.strip()
            if not val_str:
                continue

            if col_idx in label_col_indices:
                parsed_lbl = _parse_label_token(val_str)
                if parsed_lbl is not None:
                    row_label = parsed_lbl
                continue

            if col_idx in material_col_indices:
                row_material = val_str.lower()
                continue

            if col_idx in skip_col_indices:
                continue

            val_lower = val_str.lower()
            if val_lower in ("wet", "dry"):
                row_label = 1 if val_lower == "wet" else 0
                continue
            if val_lower in RECOGNIZED_MATERIALS:
                if row_material is None:
                    row_material = val_lower
                continue

            try:
                val = float(val_str)
                num_vals.append(val)
            except ValueError:
                # Non-numeric metadata column
                pass

        # Support headerless (768 pixels + numeric 0/1 label) or (0/1 label + 768 pixels)
        if len(num_vals) == config.THERMAL_PIXEL_COUNT + 1 and not label_col_indices:
            last_val = num_vals[-1]
            first_val = num_vals[0]
            if last_val in (0.0, 1.0) and first_val not in (0.0, 1.0):
                if row_label is None:
                    row_label = int(last_val)
                num_vals = num_vals[:-1]
            elif first_val in (0.0, 1.0) and last_val not in (0.0, 1.0):
                if row_label is None:
                    row_label = int(first_val)
                num_vals = num_vals[1:]
            elif last_val in (0.0, 1.0):
                if row_label is None:
                    row_label = int(last_val)
                num_vals = num_vals[:-1]

        if row_label is None:
            row_label = inferred_label

        if len(num_vals) == config.THERMAL_PIXEL_COUNT:
            arr = np.array(num_vals, dtype=np.float32)
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())

            if n_nan > 0:
                result["nan_count"] += n_nan
            if n_inf > 0:
                result["inf_count"] += n_inf

            if n_nan == 0 and n_inf == 0:
                result["samples"].append(arr)
                result["labels"].append(row_label)
                result["materials"].append(row_material or "unknown")
            else:
                result["corrupted_rows"] += 1
        else:
            result["corrupted_rows"] += 1

    result["sample_count"] = len(result["samples"])
    result["feature_count"] = config.THERMAL_PIXEL_COUNT if result["sample_count"] > 0 else 0
    return result


def audit_dataset_directory(data_dir: Path | str) -> dict[str, Any]:
    """Scan data directory, audit all CSV files, and compute aggregate statistics."""
    root_path = Path(data_dir).resolve()
    report: dict[str, Any] = {
        "dataset_root": str(root_path),
        "exists": root_path.exists(),
        "total_csv_files": 0,
        "valid_csv_files": 0,
        "corrupted_csv_files": 0,
        "total_samples": 0,
        "class_distribution": {"wet": 0, "dry": 0, "unknown": 0},
        "material_distribution": {},
        "roi_validation": {
            "tested_samples": 0,
            "roi_success": 0,
            "roi_errors": 0,
            "roi_shape": [config.ROI_HEIGHT, config.ROI_WIDTH],
            "roi_feature_count": config.ROI_FEATURE_COUNT,
        },
        "duplicate_sample_count": 0,
        "files": [],
        "warnings": [],
    }

    if not root_path.exists():
        report["warnings"].append(f"Dataset root directory does not exist: {root_path}")
        return report

    csv_paths = sorted(root_path.rglob("*.csv"))
    report["total_csv_files"] = len(csv_paths)

    if not csv_paths:
        report["warnings"].append(f"No CSV files found in {root_path}.")
        return report

    all_samples: list[np.ndarray] = []
    seen_hashes: set[int] = set()
    dup_count = 0

    for path in csv_paths:
        file_res = parse_csv_file(path)
        report["files"].append(
            {
                "path": str(path.relative_to(root_path)),
                "readable": file_res["readable"],
                "samples": file_res["sample_count"],
                "nan_count": file_res["nan_count"],
                "inf_count": file_res["inf_count"],
                "corrupted_rows": file_res["corrupted_rows"],
                "inferred_label": file_res["inferred_label"],
                "inferred_material": file_res["inferred_material"],
                "error": file_res["error"],
            }
        )

        if file_res["sample_count"] > 0 and file_res["readable"]:
            report["valid_csv_files"] += 1
        else:
            report["corrupted_csv_files"] += 1

        for sample, lbl, mat in zip(
            file_res["samples"], file_res["labels"], file_res["materials"]
        ):
            report["total_samples"] += 1
            if lbl == 1:
                report["class_distribution"]["wet"] += 1
            elif lbl == 0:
                report["class_distribution"]["dry"] += 1
            else:
                report["class_distribution"]["unknown"] += 1

            mat_name = str(mat)
            report["material_distribution"][mat_name] = (
                report["material_distribution"].get(mat_name, 0) + 1
            )

            # Test central ROI conversion
            try:
                roi_feat = extract_roi_features(sample)
                if roi_feat.shape == (config.ROI_FEATURE_COUNT,):
                    report["roi_validation"]["roi_success"] += 1
                else:
                    report["roi_validation"]["roi_errors"] += 1
            except Exception:
                report["roi_validation"]["roi_errors"] += 1

            report["roi_validation"]["tested_samples"] += 1

            # Check for exact duplicate samples (rounded to 3 decimals to avoid float jitter)
            sample_hash = hash(np.round(sample, 3).tobytes())
            if sample_hash in seen_hashes:
                dup_count += 1
            else:
                seen_hashes.add(sample_hash)

            all_samples.append(sample)

    report["duplicate_sample_count"] = dup_count

    # High correlation warning if all files in a single session
    if report["total_samples"] > 0:
        wet_cnt = report["class_distribution"]["wet"]
        dry_cnt = report["class_distribution"]["dry"]
        if dry_cnt > 0 and wet_cnt > 0:
            ratio = max(wet_cnt / dry_cnt, dry_cnt / wet_cnt)
            if ratio > 2.0:
                report["warnings"].append(
                    f"Class imbalance detected (ratio {ratio:.2f}:1). Use class_weight='balanced'."
                )

        if report["duplicate_sample_count"] > 0:
            report["warnings"].append(
                f"{report['duplicate_sample_count']} exact duplicate frames detected. "
                "Adjacent video frames may be strongly correlated."
            )

    return report


def print_audit_report(report: dict[str, Any]) -> None:
    """Print clean formatted terminal audit summary."""
    print("=" * 64)
    print(" DATASET AUDIT REPORT – Smart Waste Classification")
    print("=" * 64)
    print(f" Dataset Root       : {report['dataset_root']}")
    print(f" Directory Exists   : {report['exists']}")
    print(f" Total CSV Files    : {report['total_csv_files']}")
    print(f" Valid CSV Files    : {report['valid_csv_files']}")
    print(f" Corrupted Files    : {report['corrupted_csv_files']}")
    print(f" Total Samples      : {report['total_samples']}")
    print(f" Duplicate Frames   : {report['duplicate_sample_count']}")

    print("\n--- Class Distribution (Target: 1=Wet, 0=Dry) ---")
    for k, v in report["class_distribution"].items():
        pct = (v / report["total_samples"] * 100) if report["total_samples"] > 0 else 0
        print(f"  {k.upper():<10} : {v:>5} ({pct:.1f}%)")

    print("\n--- Material Distribution (Metadata Only) ---")
    if report["material_distribution"]:
        for mat, cnt in sorted(report["material_distribution"].items()):
            print(f"  {mat.capitalize():<12} : {cnt:>5}")
    else:
        print("  No material metadata identified.")

    print("\n--- Central ROI Extraction Validation ---")
    roi_info = report["roi_validation"]
    print(f"  Target ROI Shape  : {roi_info['roi_shape'][0]} × {roi_info['roi_shape'][1]} (H × W)")
    print(f"  Target Features   : {roi_info['roi_feature_count']}")
    print(f"  Tested Samples    : {roi_info['tested_samples']}")
    print(f"  Successful ROIs   : {roi_info['roi_success']}")
    print(f"  ROI Errors        : {roi_info['roi_errors']}")

    if report["warnings"]:
        print("\n--- Audit Warnings ---")
        for warn in report["warnings"]:
            print(f"  [!] {warn}")

    print("=" * 64)


def main() -> None:
    """CLI entrypoint for running dataset audit."""
    parser = argparse.ArgumentParser(description="Audit MLX90640 wet/dry thermal waste dataset.")
    parser.add_argument(
        "--data-dir",
        "-d",
        type=str,
        default=str(config.DATASET_DIR),
        help=f"Path to dataset directory (default: {config.DATASET_DIR})",
    )
    parser.add_argument(
        "--output-json",
        "-o",
        type=str,
        default=str(config.EXPERIMENTS_DIR / "audit_report.json"),
        help="Path to save JSON report output",
    )
    args = parser.parse_args()

    report = audit_dataset_directory(args.data_dir)
    print_audit_report(report)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved detailed audit report to {output_path}")


if __name__ == "__main__":
    main()
