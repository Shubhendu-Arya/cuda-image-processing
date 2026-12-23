"""Benchmark every operation from the command line and check that all modes agree."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python_ui.benchmark import MODE_SUFFIXES, OPERATION_LABELS, benchmark_mode, image_to_array, load_library

# CPU sharpening rounds the blurred image to whole numbers first and the GPU kernels do not,
# so their outputs can differ by up to 2 levels out of 255.
MAX_PIXEL_DIFFERENCE = 2


def largest_difference(first: np.ndarray, second: np.ndarray) -> int:
    return int(np.abs(first.astype(np.int16) - second.astype(np.int16)).max())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    library = load_library()
    image = image_to_array(Image.open(args.image))
    height, width = image.shape[:2]
    print(f"{args.image.name}: {width} x {height}, average of {args.runs} runs after one warm-up\n")
    print(f"{'Operation':<15}{'CPU ms':>10}{'Naive ms':>10}{'Optim. ms':>11}{'Naive x':>9}{'Optim. x':>10}  Outputs")

    rows = []
    all_match = True
    for key, label in OPERATION_LABELS.items():
        results = [benchmark_mode(library, image, key, mode, args.strength, args.runs) for mode in MODE_SUFFIXES]
        (cpu_ms, cpu), (naive_ms, naive), (optimized_ms, optimized) = results
        matches = max(largest_difference(cpu, naive), largest_difference(cpu, optimized)) <= MAX_PIXEL_DIFFERENCE
        all_match = all_match and matches
        print(
            f"{label:<15}{cpu_ms:>10.2f}{naive_ms:>10.2f}{optimized_ms:>11.2f}"
            f"{cpu_ms / naive_ms:>8.1f}x{cpu_ms / optimized_ms:>9.1f}x  {'match' if matches else 'DIFFERENT'}"
        )
        rows.append([label, width, height, round(cpu_ms, 3), round(naive_ms, 3), round(optimized_ms, 3), matches])

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["operation", "width", "height", "cpu_ms", "cuda_naive_ms", "cuda_optimized_ms", "outputs_match"])
            writer.writerows(rows)

    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
