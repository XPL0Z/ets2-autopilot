"""Spread the validation sessions over a whole recording, instead of taking the last ones.

Validating on the last shard of an evening gave a validation set that was 100 % night while
training was 33 % night. This takes every .npz of <folder>/train and <folder>/val (one per
session, written by prepare.py), sorts them by time (the session keys start with the date),
cuts them into --parts equal parts and moves --per-part consecutive sessions from the middle
of each part to <folder>/val, and the rest to <folder>/train. Running it again with other
values re-splits the same sessions.

It then prints the share of night (high beam on) and rain (wipers on) frames in each split,
when the .npz have them, to check that both splits look alike.

    python split_val.py data/own2                          :: 6 parts x 2 sessions -> val
    python split_val.py data/own2 --parts 8 --per-part 1   :: 8 sessions -> val
    python split_val.py data/own2 --dry-run                :: only print what would move
"""

import argparse
import shutil
from pathlib import Path

import numpy as np


def pick_val(n: int, parts: int, per_part: int) -> set[int]:
    """Indices of the validation sessions: per_part consecutive ones in the middle of each part."""
    val = set()
    for p in range(parts):
        lo, hi = n * p // parts, n * (p + 1) // parts
        start = lo + max(0, (hi - lo - per_part) // 2)
        val.update(range(start, min(start + per_part, hi)))
    return val


def shares(files: list[Path]) -> str:
    """Frames, and % of night / rain among the frames of .npz that have these labels."""
    frames = labelled = night = rain = 0
    for f in files:
        with np.load(f) as d:
            frames += len(d["steer"])
            if "lights_high" in d and "wipers" in d:
                labelled += len(d["steer"])
                night += int(d["lights_high"].sum())
                rain += int(d["wipers"].sum())
    text = f"{frames} frames"
    if labelled:
        text += f", night {100 * night / labelled:.0f} %, rain {100 * rain / labelled:.0f} %"
        if labelled < frames:
            text += f" (of the {labelled} labelled ones)"
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder with train/ and val/ written by prepare.py")
    ap.add_argument("--parts", type=int, default=6, help="number of parts of the recording (default 6)")
    ap.add_argument("--per-part", type=int, default=2, help="validation sessions per part (default 2)")
    ap.add_argument("--dry-run", action="store_true", help="print the split without moving files")
    args = ap.parse_args()

    train, val = args.folder / "train", args.folder / "val"
    files = sorted(list(train.glob("*.npz")) + list(val.glob("*.npz")), key=lambda f: f.name)
    if len(files) < args.parts * args.per_part:
        raise SystemExit(f"{len(files)} sessions in {args.folder}: fewer than {args.parts} x {args.per_part}")
    chosen = pick_val(len(files), args.parts, args.per_part)

    moved, split = 0, {"train": [], "val": []}
    for i, f in enumerate(files):
        name = "val" if i in chosen else "train"
        dst = (val if i in chosen else train) / f.name
        if dst != f:
            moved += 1
            if not args.dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(f, dst)
        split[name].append(f if args.dry_run else dst)
    print(f"{len(files)} sessions: {len(split['train'])} train, {len(split['val'])} val, "
          f"{moved} {'to move' if args.dry_run else 'moved'}")
    for name, paths in split.items():
        print(f"  {name:5}: {shares(paths)}")


if __name__ == "__main__":
    main()
