"""Extract the ETS2 dataset (WebDataset .tar shards) into .npz files ready for training.

For each session in the .tar (= one {key}.mp4 + {key}.bin.zst + {key}.json), writes
<out>/<split>/<key>.npz containing:
    frames    uint8   (N, H, W, 3)  RGB images, cropped to the road and downscaled
    steer     float32 (N,)  truck_f.gameSteer    (effective steering, ~[-1, 1])
    throttle  float32 (N,)  truck_f.gameThrottle [0, 1]
    brake     float32 (N,)  truck_f.gameBrake    [0, 1]
    speed     float32 (N,)  truck_f.speed in m/s
    paused    bool    (N,)  game paused
plus every telemetry value of FIELDS below, one per frame: turn signals, hazard, wipers, lights,
speed limit, cruise control, gear, in-game time, GPS route left, parking brake, and the truck's
world position (pos_x, pos_y, pos_z, metres) and heading (degrees, + = left).
The full table is in docs/recording.md.

With --pano, sessions recorded by record.py with the extra front/left/right views also get:
    pano        uint8   (N, 64, 512, 3)  RGB 360-degree panorama aligned with the TRUCK,
                                     -35..+10 degrees elevation, straight ahead in the middle
    head_yaw    float32 (N,)  driver's head heading, degrees (+ = left)
    head_pitch  float32 (N,)  driver's head pitch, degrees (+ = up)
    pano_ok     bool    (N,)  False when the head looked so far up or down that the views no
                              longer cover the panorama: leave those frames out of training
The extra views are attached to the driver's head, which turns on its own in curves (up to
30-45 degrees). The panorama undoes that rotation using the head angles from the telemetry, so
column 0 always looks straight behind and the center column always looks straight ahead.
Sessions without the extra views (e.g. the Hugging Face dataset) are extracted as before.

Usage:
    .venv/bin/python prepare.py ets2-dataset/ets2-train-000000.tar --split train
    .venv/bin/python prepare.py ets2-dataset/ets2-val-000000.tar --split val
    .venv/bin/python prepare.py recordings/ets2-own-*.tar --split train --pano
"""

import argparse
import json
import os
import struct
import tarfile
import tempfile
from pathlib import Path

try:
    from compression import zstd  # stdlib since Python 3.14
except ImportError:  # Python <= 3.13: pip install zstandard
    import zstandard as zstd

import cv2
import numpy as np

# --- SCS telemetry: offsets in the 32 KiB block (scs-sdk-plugin, PLUGIN_REVID 12) ---
# Layout: scs-telemetry/inc/scs-telemetry-common.hpp. Every offset below was checked on real
# recordings (neighbouring fields with known values, plausible ranges).
BLOCK = 32768
OFF_REVID = 40        # scs_values.telemetry_plugin_revision (uint32)
OFF_HEAD_ROT = 2036   # truck_fp.headOffset rotation: heading, pitch, roll (in turns)
OFF_TRUCK_POS = 2200  # truck_dp world placement: x, y, z (doubles, metres, y = up)
OFF_TRUCK_HEADING = 2224  # truck_dp world placement heading (double, in turns, + = left)
EXPECTED_REVID = 12

# name: (offset, dtype), copied as is into the .npz
FIELDS = {
    # header / common
    "paused":         (4,    "?"),    # game paused
    "game_time":      (64,   "<u4"),  # common_ui.time_abs: in-game minutes since the start
                                      # (time of day = game_time % 1440: day / night)
    # truck_i
    "gear":           (504,  "<i4"),  # truck_i.gear: < 0 = reverse, 0 = neutral
    # truck_f (floats, from 948)
    "speed":          (948,  "<f4"),  # m/s, < 0 when reversing
    "steer":          (972,  "<f4"),  # gameSteer, effective steering ~[-1, 1]
    "throttle":       (976,  "<f4"),  # gameThrottle [0, 1]
    "brake":          (980,  "<f4"),  # gameBrake [0, 1]
    "cruise_speed":   (988,  "<f4"),  # cruiseControlSpeed, m/s (0 = off)
    "route_distance": (1060, "<f4"),  # GPS route: metres left (0 = no route)
    "route_time":     (1064, "<f4"),  # GPS route: seconds left
    "speed_limit":    (1068, "<f4"),  # m/s, -1 = no limit known
    # truck_b (bools, from 1566)
    "parking_brake":  (1566, "?"),
    "wipers":         (1577, "?"),    # the only rain hint: the SDK has no weather
    "blinker_left":   (1578, "?"),    # turn signal lever (steady); 1580/1581 are the flashing lamps
    "blinker_right":  (1579, "?"),
    "lights_low":     (1583, "?"),    # low beam
    "lights_high":    (1584, "?"),    # high beam
    "hazard":         (1588, "?"),    # hazard lights (1586 is the brake light)
    "cruise_on":      (1589, "?"),    # cruise control active
}

# --- Crop (coordinates in the 1920x1080 frame) ---
# Road band below the mirrors and ABOVE the steering wheel: the wheel turns with the
# steering, so leaving it visible would let the model "cheat".
CROP_Y = (290, 635)
CROP_X = (240, 1680)
OUT_W, OUT_H = 256, 64

# --- Panorama ---
# Orientation of each extra view relative to the driver's head (multimon_config.sii):
# name: (heading deg, + = left; pitch deg, + = up; horizontal FOV deg). Sessions recorded with
# a newer record.py carry their own values in the metadata ("view_angles", "view_fov_deg").
DEFAULT_VIEWS = {"front": (0.0, -8.0, 120.0), "left": (120.0, -5.0, 120.0), "right": (-120.0, -5.0, 120.0)}
PANO_W, PANO_H = 512, 64    # 0.7 degree per pixel
PANO_ELEV = (-35.0, 10.0)   # vertical range of the panorama, degrees above the horizon
# pano_ok is False when more than this share of the panorama, outside the sector straight behind
# the truck, had to be filled in: the head looked too far up or down for the views to cover it.
PANO_MAX_HOLES = 0.015
PANO_REAR_DEG = 155.0       # |azimuth| beyond this is "straight behind" (small gaps there are normal)


def _column(blocks: np.ndarray, offset: int, dtype) -> np.ndarray:
    dt = np.dtype(dtype)
    return blocks[:, offset:offset + dt.itemsize].copy().view(dt)[:, 0]


def _wrap_deg(turns: np.ndarray) -> np.ndarray:
    """SCS angles are in turns (1 = 360 deg), stored in [0, 1): to degrees in [-180, 180)."""
    return ((turns + 0.5) % 1.0 - 0.5) * 360.0


def parse_telemetry(raw: bytes) -> dict[str, np.ndarray]:
    n = len(raw) // BLOCK
    blocks = np.frombuffer(raw, np.uint8, n * BLOCK).reshape(n, BLOCK)
    revid = _column(blocks, OFF_REVID, "<u4")
    if (bad := np.flatnonzero(revid != EXPECTED_REVID)).size:
        raise ValueError(f"unexpected plugin_revid {revid[bad[0]]} at frame {bad[0]} (expected {EXPECTED_REVID})")
    out = {name: _column(blocks, off, dt) for name, (off, dt) in FIELDS.items()}
    out["head_yaw"] = _wrap_deg(_column(blocks, OFF_HEAD_ROT, "<f4").astype(np.float64)).astype(np.float32)
    out["head_pitch"] = _wrap_deg(_column(blocks, OFF_HEAD_ROT + 4, "<f4").astype(np.float64)).astype(np.float32)
    # world position (metres, y = up) and heading (degrees, + = left), unwrapped over the session
    # so that a difference between two frames is the angle the truck turned
    for i, axis in enumerate("xyz"):
        out[f"pos_{axis}"] = _column(blocks, OFF_TRUCK_POS + 8 * i, "<f8")
    heading = _column(blocks, OFF_TRUCK_HEADING, "<f8")
    out["heading"] = np.degrees(np.unwrap(heading * 2 * np.pi)).astype(np.float32)
    return out


def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if (w, h) != (1920, 1080):
        frame_bgr = cv2.resize(frame_bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    crop = frame_bgr[CROP_Y[0]:CROP_Y[1], CROP_X[0]:CROP_X[1]]
    small = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def read_video(mp4_bytes: bytes) -> list[np.ndarray]:
    """Decode an mp4 held in memory into BGR frames. OpenCV needs a file path, so go through a
    temporary file, closed before reading so this also works on Windows."""
    fd, name = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(mp4_bytes)
        cap = cv2.VideoCapture(name)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
    finally:
        os.remove(name)
    return frames


def decode_video(mp4_bytes: bytes) -> np.ndarray:
    frames = [preprocess(f) for f in read_video(mp4_bytes)]
    return np.stack(frames) if frames else np.empty((0, OUT_H, OUT_W, 3), np.uint8)


# ---------------------------------------------------------------- panorama

def _rot_y(a):  # heading, + = turn left (camera space: +x right, +y up, -z forward)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_x(a):  # pitch, + = look up
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def pano_rays(width: int = PANO_W, height: int = PANO_H, elev=PANO_ELEV) -> np.ndarray:
    """Cylinder rays in the truck frame, shape (H, W, 3). Column W/2 looks straight ahead, the
    left half of the image is the left of the truck, both edges look straight behind."""
    az = np.deg2rad(np.linspace(180, -180, width, endpoint=False))  # + = left of straight ahead
    el = np.deg2rad(np.linspace(elev[1], elev[0], height))
    az, el = np.meshgrid(az, el)
    return np.stack([-np.sin(az), np.tan(el), -np.cos(az)], -1)


def build_panorama(views: dict[str, np.ndarray], angles: dict[str, tuple], head_yaw: float,
                   head_pitch: float, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One truck-aligned panorama from the extra views of one frame (BGR in, BGR out), and the
    mask of the pixels that no view covered (filled in from their neighbours).

    Each view's orientation is the head orientation plus its own offsets (ETS2 adds heading and
    pitch). A ray is taken from the view that sees it closest to its optical axis. The views'
    positions are ignored (they all sit ~2.5 m in front of the head): exact for distant scenery,
    slightly off for objects a few metres away."""
    h, w = rays.shape[:2]
    out = np.zeros((h, w, 3), np.uint8)
    best = np.full((h, w), np.inf)
    flat = rays.reshape(-1, 3)
    for name, img in views.items():
        yaw_v, pitch_v, fov = angles[name]
        r = _rot_y(np.deg2rad(head_yaw + yaw_v)) @ _rot_x(np.deg2rad(head_pitch + pitch_v))
        cam = flat @ r                       # = (R^T v) for every ray: truck frame -> camera frame
        ih, iw = img.shape[:2]
        f = (iw / 2) / np.tan(np.deg2rad(fov) / 2)
        z = -cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = iw / 2 + f * cam[:, 0] / z
            v = ih / 2 - f * cam[:, 1] / z
        # 1 px of slack so rays exactly on the seam between two views are not lost
        ok = (z > 1e-6) & (u >= -1) & (u <= iw) & (v >= -1) & (v <= ih)
        dist = np.where(ok, (u - iw / 2) ** 2 + (v - ih / 2) ** 2, np.inf).reshape(h, w)
        take = dist < best
        if not take.any():
            continue
        mx = np.where(ok, u, 0).reshape(h, w).astype(np.float32)
        my = np.where(ok, v, 0).reshape(h, w).astype(np.float32)
        sampled = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[take] = sampled[take]
        best = np.minimum(best, dist)
    # The views are tilted down, so their top corners leave small gaps where they meet: up to ~20
    # degrees wide straight behind the truck (hidden by the trailer anyway) and 1-3 columns at
    # +-60 degrees near the horizon. Fill them from the surrounding pixels.
    holes = np.isinf(best)
    if holes.any():
        out = cv2.inpaint(out, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return out, holes


def view_angles(meta: dict, names) -> dict[str, tuple]:
    """Orientation of each extra view: from the session metadata when present, else defaults."""
    angles = meta.get("view_angles", {})
    fovs = meta.get("view_fov_deg", {})
    out = {}
    for n in names:
        if n in angles:
            out[n] = (float(angles[n][0]), float(angles[n][1]), float(fovs.get(n, DEFAULT_VIEWS[n][2])))
        elif n in DEFAULT_VIEWS:
            out[n] = DEFAULT_VIEWS[n]
    return out


def session_panorama(parts: dict[str, bytes], meta: dict, tel: dict, n: int):
    """(pano, pano_ok) for a session with front/left/right views, else None."""
    names = [n_ for n_ in ("front", "left", "right") if f"{n_}.mp4" in parts]
    if len(names) < 3:
        return None
    angles = view_angles(meta, names)
    frames = {name: read_video(parts[f"{name}.mp4"]) for name in names}
    n = min(n, *(len(f) for f in frames.values()))
    rays = pano_rays()
    az = np.rad2deg(np.arctan2(-rays[0, :, 0], -rays[0, :, 2]))
    not_rear = np.abs(az) < PANO_REAR_DEG
    pano = np.empty((n, PANO_H, PANO_W, 3), np.uint8)
    ok = np.empty(n, bool)
    for i in range(n):
        img, holes = build_panorama({k: v[i] for k, v in frames.items()}, angles,
                                    float(tel["head_yaw"][i]), float(tel["head_pitch"][i]), rays)
        pano[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ok[i] = holes[:, not_rear].mean() <= PANO_MAX_HOLES
    return pano, ok


# ---------------------------------------------------------------- shards

def process_session(key: str, parts: dict[str, bytes], out_dir: Path, pano: bool = False) -> str:
    meta = json.loads(parts["json"])
    if meta.get("plugin_revid") != EXPECTED_REVID:
        return f"skipped (plugin_revid={meta.get('plugin_revid')})"
    tel = parse_telemetry(zstd.decompress(parts["bin.zst"]))
    frames = decode_video(parts["mp4"])
    n = min(len(frames), len(tel["steer"]))
    if len(frames) != len(tel["steer"]):
        print(f"  ! {key}: {len(frames)} frames vs {len(tel['steer'])} telemetry samples, truncated to {n}")
    extra = {}
    if pano:
        res = session_panorama(parts, meta, tel, n)
        if res is not None:
            n = min(n, len(res[0]))
            extra["pano"], extra["pano_ok"] = res
    keep = (*FIELDS, "pos_x", "pos_y", "pos_z", "heading") + (("head_yaw", "head_pitch") if extra else ())
    np.savez_compressed(out_dir / f"{key}.npz", frames=frames[:n], **{k: tel[k][:n] for k in keep},
                        **{k: v[:n] for k, v in extra.items()})
    if not extra:
        return f"{n} frames"
    bad = int((~extra["pano_ok"][:n]).sum())
    return f"{n} frames + 360 panorama" + (f" ({bad} with head looking too far up/down: pano_ok=False)" if bad else "")


def iter_sessions(tar_path: Path, extra_views: bool = False):
    """Stream the .tar and yield (key, {ext: bytes}) as soon as a session is complete.
    Tolerates a truncated .tar (partial download): the last incomplete session is skipped.
    With extra_views, the {key}.<view>.mp4 members written by record.py are kept too; they
    follow the json member, so a session is yielded once the next key starts or the tar ends."""
    needed = {"mp4", "bin.zst", "json"}
    pending: dict[str, dict[str, bytes]] = {}
    try:
        with tarfile.open(tar_path, "r|") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                name = Path(m.name).name  # never reuse the path stored in the .tar on disk
                key, _, ext = name.partition(".")
                if ext not in needed and not (extra_views and ext.endswith(".mp4")):
                    continue
                if extra_views:
                    for k in [k for k in pending if k != key and pending[k].keys() >= needed]:
                        yield k, pending.pop(k)
                pending.setdefault(key, {})[ext] = tar.extractfile(m).read()
                if not extra_views and pending[key].keys() == needed:
                    yield key, pending.pop(key)
    except (tarfile.ReadError, EOFError) as e:
        print(f"  ! end of {tar_path.name} unreadable ({e}): truncated archive, stopping here")
    for key, parts in pending.items():
        if extra_views and parts.keys() >= needed:
            yield key, parts
        else:
            print(f"  ! incomplete session skipped: {key}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tars", nargs="+", type=Path)
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--pano", action="store_true",
                    help="also build the head-corrected 360-degree panorama from record.py's extra views")
    args = ap.parse_args()

    out_dir = args.out / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for tar_path in args.tars:
        print(f"== {tar_path}")
        for key, parts in iter_sessions(tar_path, extra_views=args.pano):
            if (out_dir / f"{key}.npz").exists():
                print(f"  {key}: already done")
                continue
            print(f"  {key}: {process_session(key, parts, out_dir, pano=args.pano)}", flush=True)


if __name__ == "__main__":
    main()
