"""
GenLUPIN Dataset Generator and Sequence Scanner.

This module automates the extraction and physical preprocessing of raw radar
reflectivity volumes (SHMU Maly Javornik dataset) into unified evaluation sequences:
    - Inputs  : 5 frames (T-20 min to T0, shape: [5, 340, 340])
    - Targets : 6 frames (T+5 min to T+30 min, shape: [6, 340, 340])

Physics Pipeline:
    Raw uint8 -> dBZ -> Rain Rate (mm/h, Marshall-Palmer Z-R) -> log(R + 0.01)
    Includes a float16 bottleneck to guarantee bit-level replication with benchmark data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import re

import h5py
import numpy as np

# Official 18 convective benchmark anchors evaluated in the GenLUPIN study
DEFAULT_BENCHMARK_ANCHORS: list[str] = [
    "2018-09-02 17:25:00", "2018-09-02 18:05:00", "2018-09-02 18:45:00",
    "2018-09-02 19:25:00", "2018-09-02 20:05:00", "2018-09-02 20:45:00",
    "2018-09-02 21:25:00", "2018-09-02 22:05:00", "2018-09-03 00:00:00",
    "2018-09-03 00:40:00", "2018-09-03 01:20:00", "2018-09-03 02:00:00",
    "2018-09-03 02:40:00", "2018-09-03 03:20:00", "2018-09-03 04:00:00",
    "2018-09-03 04:40:00", "2018-09-03 05:20:00", "2018-09-03 06:00:00"
]


def raw_to_log_rainrate(data_raw: np.ndarray) -> np.ndarray:
    """Transform raw radar counts to logarithmic precipitation rates."""
    data = data_raw.astype(np.float32)
    dbz = (data * 0.5) - 32.0
    r_mmh = (10.0 ** (dbz * 0.0625)) / 27.59459
    log_r = np.log(r_mmh + 0.01)

    # Replicate legacy float16 quantization bottleneck
    log_r_f16 = log_r.astype(np.float16)
    return np.nan_to_num(log_r_f16.astype(np.float32), nan=0.0)


def read_raw_h5(filepath: Path) -> np.ndarray:
    """Extract and parse the 2D reflectivity matrix from an SHMU HDF5 file."""
    with h5py.File(filepath, "r") as f:
        if "dBZ" in f and "data" in f["dBZ"] and "data" in f["dBZ"]["data"]:
            raw_data = f["dBZ"]["data"]["data"][()]
        elif "dataset" in f:
            raw_data = f["dataset"][()]
        else:
            raw_data = None
            def _visitor(name, node):
                nonlocal raw_data
                if isinstance(node, h5py.Dataset) and node.ndim == 2:
                    raw_data = node[()]
            f.visititems(_visitor)

        if raw_data is None:
            raise ValueError(f"Could not locate 2D radar reflectivity array in {filepath.name}")

    return raw_to_log_rainrate(raw_data)


def build_file_catalog(raw_dir: Path) -> dict[datetime, Path]:
    """Index all raw radar files by extracting 12-digit timestamps (YYYYMMDDHHMM)."""
    catalog: dict[datetime, Path] = {}
    pattern = re.compile(r"(\d{12})")
    for file_path in raw_dir.rglob("*.h5"):
        match = pattern.search(file_path.name)
        if match:
            dt = datetime.strptime(match.group(1), "%Y%m%d%H%M")
            catalog[dt] = file_path
    return catalog


def save_sample_h5(output_file: Path, anchor_str: str, inputs: np.ndarray, targets: np.ndarray) -> None:
    """Save the consolidated sequence into a compressed HDF5 container."""
    with h5py.File(output_file, "w") as f:
        f.attrs["anchor_time"] = anchor_str
        f.create_dataset("inputs", data=inputs, compression="gzip")
        f.create_dataset("targets", data=targets, compression="gzip")


def generate_single_sample(
    catalog: dict[datetime, Path],
    anchor_dt: datetime,
    output_dir: Path,
    verbose_skip: bool = True
) -> bool:
    """Verify temporal continuity and compile an 11-frame evaluation sequence."""
    # 5 input frames: T-20, T-15, T-10, T-5, T0
    input_dts = [anchor_dt - timedelta(minutes=5 * i) for i in range(4, -1, -1)]
    # 6 target frames: T+5, T+10, T+15, T+20, T+25, T+30
    target_dts = [anchor_dt + timedelta(minutes=5 * i) for i in range(1, 7)]
    all_dts = input_dts + target_dts

    # Strict zero-gap validation
    missing = [dt.strftime("%Y%m%d%H%M") for dt in all_dts if dt not in catalog]
    if missing:
        if verbose_skip:
            anchor_str = anchor_dt.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[-] [SKIP] Anchor {anchor_str}: Missing {len(missing)} frame(s) ({missing[0]} etc.)")
        return False

    inputs = np.stack([read_raw_h5(catalog[dt]) for dt in input_dts])
    targets = np.stack([read_raw_h5(catalog[dt]) for dt in target_dts])

    anchor_str = anchor_dt.strftime("%Y-%m-%d %H:%M:%S")
    out_name = f"sample_{anchor_dt.strftime('%Y%m%d_%H%M%S')}.h5"
    save_sample_h5(output_dir / out_name, anchor_str, inputs, targets)
    print(f"[✓] [SUCCESS] Generated: {out_name} | Inputs: {inputs.shape}, Targets: {targets.shape}")
    return True


def discover_continuous_windows(
    catalog: dict[datetime, Path],
    min_rainrate_mmh: float = 5.0
) -> list[tuple[datetime, float]]:
    """Scan the catalog for continuous 11-frame sequences exhibiting convective activity."""
    sorted_dts = sorted(catalog.keys())
    valid_anchors: list[tuple[datetime, float]] = []

    print("\n[SEARCH] Scanning raw archive for continuous 11-frame windows (50-minute blocks)...")
    log_threshold = np.log(min_rainrate_mmh + 0.01)

    for i in range(len(sorted_dts) - 10):
        window = sorted_dts[i:i + 11]

        # Enforce exact 5-minute sampling interval
        is_continuous = all(
            (window[j + 1] - window[j]) == timedelta(minutes=5)
            for j in range(10)
        )

        if is_continuous:
            anchor = window[4]  # Frame index 4 is Anchor T0
            frame_anchor = read_raw_h5(catalog[anchor])
            max_log_val = float(np.max(frame_anchor))

            if max_log_val >= log_threshold:
                max_r = float(np.exp(max_log_val) - 0.01)
                valid_anchors.append((anchor, max_r))

    return valid_anchors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GenLUPIN Evaluation Dataset Generator & Quality Assurance Pipeline"
    )
    parser.add_argument(
        "--raw-dir", "-r",
        type=str,
        default="demo_raw",
        help="Path to directory containing raw radar files (.h5). Default: 'demo_raw'"
    )
    parser.add_argument(
        "--out-dir", "-o",
        type=str,
        default="dataset_samples",
        help="Output directory for generated samples. Default: 'dataset_samples'"
    )
    parser.add_argument(
        "--auto-discover",
        action="store_true",
        help="Automatically scan archive and extract all continuous convective events."
    )
    parser.add_argument(
        "--min-rain",
        type=float,
        default=5.0,
        help="Peak rain intensity threshold (mm/h) for auto-discovery. Default: 5.0"
    )
    parser.add_argument(
        "--single-anchor", "-s",
        type=str,
        default=None,
        help="Process a specific anchor timestamp. Format: 'YYYY-MM-DD HH:MM:SS'"
    )

    args = parser.parse_args()

    raw_path = Path(args.raw_dir)
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[INIT] Indexing raw radar archive from: '{raw_path}'...")
    catalog = build_file_catalog(raw_path)
    print(f"[INIT] Indexed {len(catalog)} raw radar file(s).")

    if not catalog:
        print(f"[ERROR] No valid HDF5 radar files found in '{raw_path}'. Aborting.")
        return

    # Scenario 1: User specifies a single anchor timestamp
    if args.single_anchor:
        t0 = datetime.strptime(args.single_anchor, "%Y-%m-%d %H:%M:%S")
        generate_single_sample(catalog, t0, out_path, verbose_skip=True)
        return

    # Scenario 2: Autonomous discovery of convective sequences
    if args.auto_discover:
        candidates = discover_continuous_windows(catalog, min_rainrate_mmh=args.min_rain)
        print(f"[DISCOVER] Found {len(candidates)} continuous sequence(s) matching convective criteria.")

        for dt, max_r in candidates:
            print(f"[PROCESS] Event: {dt.strftime('%Y-%m-%d %H:%M:%S')} (Peak Intensity: {max_r:.2f} mm/h)")
            generate_single_sample(catalog, dt, out_path, verbose_skip=False)
        return

    # Scenario 3: Standard official benchmark mode
    print("\n[BENCHMARK] Executing standard benchmark sequence extraction...")
    success_count = 0
    skipped_count = 0

    for anchor_str in DEFAULT_BENCHMARK_ANCHORS:
        t0 = datetime.strptime(anchor_str, "%Y-%m-%d %H:%M:%S")
        if generate_single_sample(catalog, t0, out_path, verbose_skip=False):
            success_count += 1
        else:
            skipped_count += 1

    if skipped_count > 0:
        print(f"[-] [INFO] Skipped {skipped_count} benchmark anchor(s) lacking complete 11-frame sequences in '{raw_path}'.")

    print("-" * 65)
    print(f"[COMPLETE] Generated {success_count}/{len(DEFAULT_BENCHMARK_ANCHORS)} benchmark sample(s) in '{out_path}'.")


if __name__ == "__main__":
    main()