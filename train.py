"""Train a small CNN (NVIDIA PilotNet style) to predict steering from the camera image.

Data:   the .npz files written by prepare.py (data/processed/{train,val})
Output: models/pilotnet.pt (best epoch on validation), models/pilotnet_last.pt (last epoch)
        + models/history.csv

Runs on an NVIDIA GPU (CUDA), Intel GPU (XPU) or CPU, picked automatically.
All images stay in CPU memory as uint8 (~6 GB for 123k frames) and only each batch is sent
to the device, through small pinned buffers on CUDA. Keeping the whole set on an 8 GB GPU
made Windows page GPU memory to RAM as soon as another app used the GPU, and an epoch went
from 22 s to 160 s. No DataLoader either, so nothing slow on Windows.

Best epoch: the lowest turn MAE among the epochs whose overall MAE beats the "always 0"
baseline (otherwise a model that weaves on straight road can win on turns alone). If no
epoch beats it, the lowest turn MAE overall.

Usage:
    python train.py                    # default training, auto device
    python train.py --epochs 5         # quick test
    python train.py --device cpu       # force CPU
"""

import argparse
import csv
import glob
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MIN_SPEED = 1.0  # m/s: skip frames where the truck is almost stopped
TURN = 0.05      # |steer| above this counts as a turn
CONDITIONS = ("lights_high", "wipers")  # night and rain hints, written by prepare.py


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def load_split(folder: Path):
    """Frames (uint8 CPU tensor), steering, and the CONDITIONS labels per frame, with "known"
    False for the frames of .npz written before prepare.py extracted them.

    The frames are copied file by file into one preallocated tensor, so the peak memory is the
    dataset plus one file, not twice the dataset as with np.concatenate."""
    parts, steer, conds = [], [], {c: [] for c in ("known", *CONDITIONS)}
    for f in sorted(glob.glob(str(folder / "*.npz"))):
        d = np.load(f)
        keep = (d["speed"] >= MIN_SPEED) & ~d["paused"]
        parts.append(d["frames"][keep])
        steer.append(d["steer"][keep])
        known = all(c in d for c in CONDITIONS)
        conds["known"].append(np.full(int(keep.sum()), known))
        for c in CONDITIONS:
            conds[c].append(d[c][keep].astype(bool) if known else np.zeros(int(keep.sum()), bool))
    if not parts:
        raise SystemExit(f"No .npz in {folder}: run prepare.py first")
    frames = torch.empty((sum(len(p) for p in parts), *parts[0].shape[1:]), dtype=torch.uint8)
    i = 0
    while parts:
        p = parts.pop(0)
        frames[i:i + len(p)] = torch.from_numpy(p)
        i += len(p)
    conds = {c: np.concatenate(v) for c, v in conds.items()}
    return frames, np.concatenate(steer).astype(np.float32), conds


class Batches:
    """Send batches of CPU uint8 frames to the device.

    On CUDA, each batch is gathered into one of two pinned buffers and copied asynchronously, so
    the next batch is gathered on the CPU while the GPU trains on the current one. An event per
    buffer makes sure a buffer is not overwritten before its copy has finished."""

    def __init__(self, frames: torch.Tensor, device: torch.device, batch: int):
        self.frames, self.device, self.n = frames, device, 0
        self.pinned = device.type == "cuda"
        if self.pinned:
            shape = (batch, *frames.shape[1:])
            self.bufs = [torch.empty(shape, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            self.done = [torch.cuda.Event() for _ in range(2)]

    def get(self, idx: torch.Tensor) -> torch.Tensor:
        """Frames idx (CPU int64) as a (B, H, W, 3) uint8 tensor on the device."""
        if not self.pinned:
            return self.frames[idx].to(self.device)
        k = self.n % 2
        self.n += 1
        self.done[k].synchronize()  # the previous copy from this buffer is over
        buf = self.bufs[k][:len(idx)]
        torch.index_select(self.frames, 0, idx, out=buf)
        x = buf.to(self.device, non_blocking=True)
        self.done[k].record()
        return x


def to_batch(frames_u8: torch.Tensor, augment: bool) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1], with optional augmentation."""
    x = frames_u8.permute(0, 3, 1, 2).float().div_(255.0)
    if augment:
        b = x.shape[0]
        # brightness / contrast jitter (day, night, weather), different for each image
        contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
        brightness = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.15, 0.15)
        x = ((x - 0.5) * contrast + 0.5 + brightness).clamp_(0, 1)
        # No horizontal flip: traffic drives on the right, a mirrored image would teach left-hand driving.
    return x


class PilotNet(nn.Module):
    """PilotNet (Bojarski et al., NVIDIA 2016) adapted to 64x256 images."""

    def __init__(self):
        super().__init__()

        def block(cin, cout, k, s):
            return nn.Sequential(nn.Conv2d(cin, cout, k, s), nn.BatchNorm2d(cout), nn.ELU())

        self.features = nn.Sequential(
            block(3, 24, 5, 2),   # -> 30 x 126
            block(24, 36, 5, 2),  # -> 13 x 61
            block(36, 48, 5, 2),  # -> 5 x 29
            block(48, 64, 3, 1),  # -> 3 x 27
            block(64, 64, 3, 1),  # -> 1 x 25
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 1 * 25, 100), nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(100, 50), nn.ELU(),
            nn.Linear(50, 10), nn.ELU(),
            nn.Linear(10, 1),
        )

    def forward(self, x):
        x = (x - 0.5) / 0.25  # simple normalization
        return self.head(self.features(x))


def balanced_weights(steer, bins=(0, 0.02, 0.05, 0.1, 0.2, 0.4, 10)):
    """Sampling weights inversely proportional to the frequency of each |steer| bin:
    without this, 75 % of frames are straight road and the model always predicts ~0."""
    idx = np.digitize(np.abs(steer), bins) - 1
    counts = np.bincount(idx, minlength=len(bins) - 1).astype(np.float64)
    w = 1.0 / np.maximum(counts[idx], 1)
    w = np.sqrt(w)  # partial rebalancing: keep some of the real distribution
    return torch.as_tensor(w / w.sum(), dtype=torch.float32)


@torch.no_grad()
def predict(model, batches: Batches, n: int, batch: int) -> np.ndarray:
    model.eval()
    order = torch.arange(n)
    return torch.cat([model(to_batch(batches.get(order[i:i + batch]), augment=False))
                      for i in range(0, n, batch)]).squeeze(1).float().cpu().numpy()


def errors(preds: np.ndarray, steer: np.ndarray) -> dict:
    err = np.abs(preds - steer)
    turning = np.abs(steer) > TURN
    return {"mae": float(err.mean()) if len(err) else float("nan"),
            "mae_turns": float(err[turning].mean()) if turning.any() else float("nan")}


def gain(mae: float, base: float) -> float:
    """Improvement over the 'always 0' baseline in %: positive = better than driving straight."""
    return 100.0 * (1.0 - mae / base) if base > 0 else float("nan")


def report_conditions(preds: np.ndarray, steer: np.ndarray, conds: dict):
    """Validation error for day, night (high beam on) and rain (wipers on), next to 'always 0'.
    Frames from .npz without these labels only count in "unknown" and "all"."""
    known, night, rain = conds["known"], conds["lights_high"], conds["wipers"]
    if not known.any():
        print("(no lights_high / wipers in the validation .npz: run prepare.py again for day/night/rain errors)")
    print(f"{'condition':9} {'frames':>7} {'MAE':>7} {'always 0':>9} {'turn MAE':>9} {'always 0':>9}")
    for name, mask in (("day", known & ~night & ~rain), ("night", night), ("rain", rain), ("unknown", ~known),
                       ("all", np.ones_like(known))):
        if mask.any():
            m, b = errors(preds[mask], steer[mask]), errors(np.zeros(int(mask.sum())), steer[mask])
            print(f"{name:9} {int(mask.sum()):7d} {m['mae']:7.4f} {b['mae']:9.4f} "
                  f"{m['mae_turns']:9.4f} {b['mae_turns']:9.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=1024, help="batch size for validation")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto", help="auto | cuda | xpu | cpu")
    ap.add_argument("--threads", type=int, default=4,
                    help="PyTorch CPU threads; on a laptop CPU (Core Ultra U), 4 is faster than 12")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"device: {device} ({torch.cuda.get_device_name()})")
    else:
        print(f"device: {device}")
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)

    xtr, ytr, _ = load_split(args.data / "train")
    xva, yva, cva = load_split(args.data / "val")
    print(f"train: {len(ytr)} images | val: {len(yva)} images "
          f"({(xtr.numel() + xva.numel()) / 1e9:.1f} GB in CPU memory)")

    # Baseline: a "model" that always answers straight ahead (0)
    base = errors(np.zeros_like(yva), yva)
    print(f"'always 0' baseline -> val MAE {base['mae']:.4f} | turn MAE {base['mae_turns']:.4f}")

    weights = balanced_weights(ytr)  # sampled on the CPU, where the frames are
    train_batches, val_batches = Batches(xtr, device, args.batch), Batches(xva, device, args.eval_batch)
    ytr_dev = torch.from_numpy(ytr).to(device)

    model = PilotNet().to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.1)

    # Selection: the error in turns is what matters for driving, but the overall error is
    # dominated by straight road, so an epoch must first beat "always 0" there. The tuple key
    # puts every epoch that beats it ahead of every epoch that does not.
    best_key, best_epoch = (2, float("inf")), 0
    with open(args.out / "history.csv", "w", newline="", encoding="utf-8") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "train_loss", "val_mae", "val_mae_turns", "gain_pct", "gain_turns_pct",
                      "seconds", "saved"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            # weighted sampling (with replacement): turns come up more often than straight road
            order = torch.multinomial(weights, len(ytr), replacement=True)
            order_dev = order.to(device)
            total = torch.zeros((), device=device)
            for i in range(0, len(order), args.batch):
                x = to_batch(train_batches.get(order[i:i + args.batch]), augment=True)
                y = ytr_dev[order_dev[i:i + args.batch]].unsqueeze(1)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                total += loss.detach() * len(y)
            sched.step()
            train_loss = total.item() / len(order)
            m = errors(predict(model, val_batches, len(yva), args.eval_batch), yva)
            m["gain_pct"], m["gain_turns_pct"] = gain(m["mae"], base["mae"]), gain(m["mae_turns"], base["mae_turns"])
            dt = time.time() - t0

            ckpt = {"model": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": epoch, **m}
            torch.save(ckpt, args.out / "pilotnet_last.pt")
            key = (0 if m["mae"] < base["mae"] else 1, m["mae_turns"])
            saved = key < best_key
            if saved:
                best_key, best_epoch = key, epoch
                torch.save(ckpt, args.out / "pilotnet.pt")
            flag = ("  <- best, saved" if saved else "") + \
                   ("  (worse than 'always 0' overall)" if m["mae"] >= base["mae"] else "")
            print(f"epoch {epoch:2d}/{args.epochs} | loss {train_loss:.4f} | "
                  f"val MAE {m['mae']:.4f} ({m['gain_pct']:+.0f}%) | "
                  f"turn MAE {m['mae_turns']:.4f} ({m['gain_turns_pct']:+.0f}%) | {dt:.0f}s{flag}", flush=True)
            log.writerow([epoch, train_loss, m["mae"], m["mae_turns"], round(m["gain_pct"], 2),
                          round(m["gain_turns_pct"], 2), round(dt, 1), int(saved)])
            fh.flush()

    if best_key[0]:
        print("! no epoch beat 'always 0' overall: pilotnet.pt is the best on turns only")
    print(f"\nbest epoch {best_epoch} -> pilotnet.pt | last epoch {args.epochs} -> pilotnet_last.pt")
    model.load_state_dict(torch.load(args.out / "pilotnet.pt", map_location=device)["model"])
    report_conditions(predict(model, val_batches, len(yva), args.eval_batch), yva, cva)


if __name__ == "__main__":
    main()
