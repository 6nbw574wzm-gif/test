#!/usr/bin/env python3
"""
Run OmniCardio PPG->ECG rhythm-response smoke test at 60, 72, and 90 BPM.

Run from the CardioModel project root:
    python rhythm_response_test.py

Requires the existing benchmark_ppg_to_ecg.py and its dependencies.
This is a software-behavior test using synthetic PPG, NOT clinical validation.
"""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent
FS = 125
DURATION = 4.0
N = int(FS * DURATION)
BENCHMARK_SCRIPT = ROOT / "benchmark_ppg_to_ecg.py"
INPUT_PATH = ROOT / "ppg_500.npy"
BENCHMARK_DIR = ROOT / "benchmark_output"
RESULT_DIR = ROOT / "rhythm_response_output"
TARGET_HR = [60, 72, 90]


def make_synthetic_ppg(hr_bpm: float, seed: int) -> np.ndarray:
    """Create a deterministic, pulse-like 4 s PPG waveform."""
    rng = np.random.default_rng(seed)
    t = np.arange(N, dtype=np.float32) / FS
    signal = np.zeros(N, dtype=np.float32)

    period = 60.0 / float(hr_bpm)
    beat_times = np.arange(0.25, DURATION, period, dtype=np.float64)

    # Deliberately use a simple repeatable morphology so only the beat
    # interval changes between the three test inputs.
    for i in range(N):
        ti = float(t[i])
        value = 0.0

        for beat_time in beat_times:
            phase = ti - float(beat_time)
            if phase < 0.0:
                continue

            # Systolic pulse: fast rise and slower decay.
            if phase < 0.16:
                x = phase / 0.16
                main = (x ** 2.2) * np.exp(2.2 * (1.0 - x))
            elif phase < 0.95:
                main = np.exp(-(phase - 0.16) / 0.31)
            else:
                main = 0.0

            # Small delayed reflected-wave component.
            reflected_phase = phase - 0.27
            if 0.0 <= reflected_phase < 0.55:
                reflected = 0.16 * np.exp(-reflected_phase / 0.19) * (
                    1.0 - np.exp(-reflected_phase / 0.035)
                )
            else:
                reflected = 0.0

            value += main + reflected

        baseline = 0.025 * np.sin(2.0 * np.pi * 0.22 * ti)
        noise = float(rng.normal(0.0, 0.004))
        signal[i] = value + baseline + noise

    # Same simple [-1, 1] fixture scaling used for the earlier smoke test.
    signal -= signal.min()
    peak = float(signal.max())
    if peak > 0:
        signal = (2.0 * signal / peak) - 1.0

    return signal.astype(np.float32)


def detect_positive_peaks(wave: np.ndarray):
    """Detect candidate positive R-like peaks; heuristic, not ECG analysis."""
    x = np.asarray(wave, dtype=np.float64).reshape(-1)
    if x.size < 3 or not np.isfinite(x).all():
        return np.array([], dtype=int)

    # Restrict to positive local maxima above an adaptive threshold.
    threshold = float(np.median(x) + 0.55 * np.std(x))
    candidates = np.where(
        (x[1:-1] > x[:-2]) &
        (x[1:-1] >= x[2:]) &
        (x[1:-1] > threshold)
    )[0] + 1

    if candidates.size == 0:
        return np.array([], dtype=int)

    # Keep the strongest candidate within a 400 ms refractory window.
    min_distance = int(0.40 * FS)
    selected = []
    for idx in candidates[np.argsort(x[candidates])[::-1]]:
        if all(abs(int(idx) - kept) >= min_distance for kept in selected):
            selected.append(int(idx))

    return np.array(sorted(selected), dtype=int)


def main():
    if not BENCHMARK_SCRIPT.exists():
        raise FileNotFoundError(
            f"Cannot find {BENCHMARK_SCRIPT.name}. "
            "Place this script in the CardioModel project root."
        )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve the user's existing input file, if present.
    original_input = INPUT_PATH.read_bytes() if INPUT_PATH.exists() else None

    results = []
    plot_rows = []

    try:
        for hr in TARGET_HR:
            print("\n" + "=" * 64)
            print(f"Testing synthetic PPG at {hr} BPM")
            print("=" * 64)

            ppg = make_synthetic_ppg(hr, seed=20261218 + hr)
            np.save(INPUT_PATH, ppg)

            # Reuse the already-tested official benchmark pipeline.
            subprocess.run(
                [sys.executable, str(BENCHMARK_SCRIPT)],
                cwd=ROOT,
                check=True,
            )

            baseline_path = BENCHMARK_DIR / "ppg_to_ecg_baseline.npz"
            if not baseline_path.exists():
                raise FileNotFoundError(
                    f"Benchmark did not create {baseline_path}"
                )

            with np.load(baseline_path, allow_pickle=False) as data:
                saved_ppg = data["ppg"].copy()
                ecg = data["ecg"].squeeze().copy()
                codes = data["generated_codes"].copy()

            ecg_peaks = detect_positive_peaks(ecg)

            # Ignore edge peaks when estimating RR, since the model may
            # produce boundary artifacts in a short 4-second window.
            interior = ecg_peaks[
                (ecg_peaks >= int(0.30 * FS)) &
                (ecg_peaks <= int((DURATION - 0.30) * FS))
            ]
            rr = np.diff(interior) / FS if len(interior) >= 2 else np.array([])
            estimated_hr = (
                float(60.0 / np.median(rr)) if rr.size else float("nan")
            )

            result_file = RESULT_DIR / f"result_{hr}bpm.npz"
            np.savez_compressed(
                result_file,
                target_hr_bpm=np.float32(hr),
                ppg=saved_ppg,
                ecg=ecg,
                generated_codes=codes,
                detected_ecg_peak_indices=ecg_peaks,
                interior_ecg_peak_indices=interior,
                rr_intervals_seconds=rr,
                estimated_hr_bpm=np.float32(estimated_hr),
            )

            results.append({
                "target_ppg_bpm": hr,
                "detected_ecg_peaks": len(interior),
                "median_rr_seconds": (
                    float(np.median(rr)) if rr.size else ""
                ),
                "estimated_ecg_bpm": (
                    round(estimated_hr, 1) if np.isfinite(estimated_hr) else ""
                ),
                "result_file": str(result_file),
            })
            plot_rows.append((hr, saved_ppg, ecg, ecg_peaks))

            print(f"Target PPG rate: {hr} BPM")
            print(f"Generated ECG shape: {ecg.shape}")
            print(f"Detected interior positive peaks: {len(interior)}")
            print(f"Estimated ECG rate: {estimated_hr:.1f} BPM"
                  if np.isfinite(estimated_hr)
                  else "Estimated ECG rate: insufficient peaks")
            print(f"Saved: {result_file}")

    finally:
        # Restore the user's original ppg_500.npy to avoid leaving the
        # project input silently changed by this experiment.
        if original_input is not None:
            INPUT_PATH.write_bytes(original_input)
        elif INPUT_PATH.exists():
            INPUT_PATH.unlink()

    # Save summary CSV.
    csv_path = RESULT_DIR / "summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Plot all three PPG/ECG pairs.
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    time_axis = np.arange(N) / FS

    for row, (hr, ppg, ecg, peaks) in enumerate(plot_rows):
        axes[row, 0].plot(time_axis, ppg)
        axes[row, 0].set_title(f"Input synthetic PPG — target {hr} BPM")
        axes[row, 0].set_ylabel("Amplitude")
        axes[row, 0].grid(True, alpha=0.3)

        axes[row, 1].plot(time_axis, ecg)
        if len(peaks):
            axes[row, 1].scatter(
                peaks / FS, ecg[peaks], marker="x", zorder=3,
                label="Detected positive peaks"
            )
            axes[row, 1].legend(loc="upper right")
        axes[row, 1].set_title(f"Generated ECG — target {hr} BPM")
        axes[row, 1].set_ylabel("Amplitude")
        axes[row, 1].grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time (seconds)")
    axes[-1, 1].set_xlabel("Time (seconds)")
    fig.suptitle("OmniCardio synthetic rhythm-response smoke test")
    fig.tight_layout()
    plot_path = RESULT_DIR / "rhythm_response_comparison.png"
    fig.savefig(plot_path, dpi=170)
    plt.close(fig)

    print("\n" + "=" * 64)
    print("RHYTHM RESPONSE SUMMARY")
    print("=" * 64)
    for row in results:
        print(
            f"Input {row['target_ppg_bpm']:>2} BPM | "
            f"ECG peaks: {row['detected_ecg_peaks']} | "
            f"Estimated ECG: {row['estimated_ecg_bpm']} BPM"
        )

    print(f"\nSummary CSV: {csv_path}")
    print(f"Comparison plot: {plot_path}")
    print("\nReminder: synthetic-input software test only; not clinical validation.")


if __name__ == "__main__":
    main()
