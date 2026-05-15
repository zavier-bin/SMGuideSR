#!/usr/bin/env python3
import argparse
import glob
import os
from statistics import mean

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


TAGS = {
    "psnr": "SRMetrics/psnr",
    "ssim": "SRMetrics/Ssim",
    "sam": "SRMetrics/sam",
    "ergas": "SRMetrics/ergas",
}


def resolve_event_files(paths):
    files = []
    for path in paths:
        matches = glob.glob(path)
        if not matches and os.path.isdir(path):
            matches = glob.glob(os.path.join(path, "**", "events.out.tfevents*"), recursive=True)
        elif matches:
            expanded = []
            for match in matches:
                if os.path.isdir(match):
                    expanded.extend(glob.glob(os.path.join(match, "**", "events.out.tfevents*"), recursive=True))
                else:
                    expanded.append(match)
            matches = expanded
        files.extend(matches)
    return sorted(dict.fromkeys(files))


def read_scalars(event_file):
    accumulator = EventAccumulator(event_file)
    accumulator.Reload()
    available = set(accumulator.Tags().get("scalars", []))
    missing = [tag for tag in TAGS.values() if tag not in available]
    if missing:
        raise ValueError(f"missing scalar tags in {event_file}: {missing}")
    return {
        name: {item.step: float(item.value) for item in accumulator.Scalars(tag)}
        for name, tag in TAGS.items()
    }


def select_step(scalars, psnr_tolerance):
    psnr = scalars["psnr"]
    sam = scalars["sam"]
    best_psnr_step = max(psnr, key=psnr.get)
    psnr_floor = psnr[best_psnr_step] - psnr_tolerance
    candidates = [step for step, value in psnr.items() if value >= psnr_floor and step in sam]
    selected_step = min(
        candidates,
        key=lambda step: (
            sam[step],
            -psnr[step],
            scalars["ergas"].get(step, float("inf")),
        ),
    )
    return best_psnr_step, selected_step


def format_metrics(scalars, step):
    return (
        scalars["psnr"][step],
        scalars["ssim"][step],
        scalars["sam"][step],
        scalars["ergas"][step],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Select SR checkpoint epoch by lowest SAM within a PSNR tolerance of best PSNR."
    )
    parser.add_argument("paths", nargs="+", help="Event file, glob, or run directory.")
    parser.add_argument("--psnr-tolerance", type=float, default=0.02)
    args = parser.parse_args()

    event_files = resolve_event_files(args.paths)
    if not event_files:
        raise SystemExit("No TensorBoard event files found.")

    selected_rows = []
    for event_file in event_files:
        scalars = read_scalars(event_file)
        best_step, selected_step = select_step(scalars, args.psnr_tolerance)
        best = format_metrics(scalars, best_step)
        selected = format_metrics(scalars, selected_step)
        selected_rows.append(selected)
        print(event_file)
        print(
            f"  best_psnr: step={best_step} "
            f"{best[0]:.4f} / {best[1]:.4f} / {best[2]:.4f} / {best[3]:.4f}"
        )
        print(
            f"  selected : step={selected_step} "
            f"{selected[0]:.4f} / {selected[1]:.4f} / {selected[2]:.4f} / {selected[3]:.4f}"
        )

    if len(selected_rows) > 1:
        cols = list(zip(*selected_rows))
        print("selected_mean: " + " / ".join(f"{mean(values):.4f}" for values in cols))


if __name__ == "__main__":
    main()
