"""Shrink record.py shards (.tar) as much as possible before uploading them.

The videos are almost all of the size, and an H.264 mp4 does not shrink with zip/xz/zstd. So
each {key}.mp4 / {key}.<view>.mp4 is re-encoded with a stronger codec (AV1 by default, HEVC with
--codec hevc), and the telemetry {key}.bin.zst is recompressed at zstd level 22 (it is tiny anyway).
The .json is copied as is. The output .tar keeps the same member names and order, so
prepare.py reads it unchanged (OpenCV decodes HEVC and AV1 through its bundled FFmpeg).

Re-encoding is lossy: the recordings are already H.264 CRF 20, and each generation loses a little.
--verify decodes both versions and prints the PSNR on the full frame and on the 256x64 road crop
that the model actually sees (above ~40 dB the difference is invisible). A video that does not get
smaller is kept as it was.

Measured on a 41 s session (all 4 views, 109.6 MB), PSNR of the road crop:
    av1  crf 36 (default)   21.4 MB  19 %   41.1 dB    ~1.3 min
    av1  crf 30             35.2 MB  32 %   42.5 dB    ~1.3 min
    hevc crf 24, slow       52.5 MB  48 %   43.2 dB    ~5 min

    python compress.py recordings                             :: every .tar -> recordings_compressed/
    python compress.py recordings/*.tar --verify              :: same + quality check
    python compress.py recordings/x.tar --crf 30              :: better quality, bigger

Requirements: ffmpeg with libsvtav1 (or libx265 for --codec hevc) on the PATH, opencv-python, numpy, and zstd
(stdlib on Python 3.14, else pip install zstandard).
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

try:
    from compression import zstd  # stdlib since Python 3.14

    def zstd_compress(data: bytes, level: int) -> bytes:
        return zstd.compress(data, level=level)
except ImportError:  # Python <= 3.13: pip install zstandard
    import zstandard as zstd

    def zstd_compress(data: bytes, level: int) -> bytes:
        return zstd.ZstdCompressor(level=level).compress(data)

import cv2
import numpy as np

# encoder settings per codec: ffmpeg arguments, default CRF (lower = better and bigger)
CODECS = {
    # hvc1 tag: plays in more players (QuickTime, browsers); 10 bit compresses better even from 8 bit
    "hevc": (["-c:v", "libx265", "-tag:v", "hvc1", "-pix_fmt", "yuv420p10le",
              "-x265-params", "log-level=error"], 24, "slow"),
    "av1": (["-c:v", "libsvtav1", "-pix_fmt", "yuv420p10le", "-svtav1-params", "tune=0"], 36, "4"),
}
CROP_Y, CROP_X, OUT_W, OUT_H = (290, 635), (240, 1680), 256, 64  # same crop as prepare.py


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        sys.exit("ffmpeg not found on the PATH (winget install ffmpeg)")
    return path


def reencode(src: Path, dst: Path, codec: str, crf: int, preset: str):
    args, _, _ = CODECS[codec]
    cmd = [ffmpeg_path(), "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0", *args,
           "-crf", str(crf), "-preset", preset, "-an", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def road_crop(f: np.ndarray) -> np.ndarray:
    crop = f[CROP_Y[0]:CROP_Y[1], CROP_X[0]:CROP_X[1]]
    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


def compare(orig: Path, new: Path, main_view: bool) -> str:
    a, b = read_frames(orig), read_frames(new)
    if len(a) != len(b):
        raise RuntimeError(f"frame count changed: {len(a)} -> {len(b)}")
    if not a:
        raise RuntimeError("no frame decoded")
    step = max(1, len(a) // 30)  # ~30 frames are enough for an average
    full = np.mean([psnr(a[i], b[i]) for i in range(0, len(a), step)])
    out = f"{len(a)} frames, PSNR {full:.1f} dB"
    if main_view and a[0].shape[:2] == (1080, 1920):
        crop = np.mean([psnr(road_crop(a[i]), road_crop(b[i])) for i in range(0, len(a), step)])
        out += f", road crop {crop:.1f} dB"
    return out


def mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def compress_tar(src: Path, dst: Path, args) -> tuple[int, int]:
    """Write the compressed copy of src to dst. Returns (bytes in, bytes out) of the members."""
    total_in = total_out = 0
    tmp_dir = Path(tempfile.mkdtemp(prefix="compress_"))
    part = dst.with_suffix(".tar.part")  # renamed at the end: an interrupted run leaves no bad .tar
    try:
        with tarfile.open(src, "r|") as tin, tarfile.open(part, "w", format=tarfile.USTAR_FORMAT) as tout:
            for m in tin:
                if not m.isfile():
                    continue
                name = Path(m.name).name  # never reuse the path stored in the .tar on disk
                data = tin.extractfile(m).read()
                t0 = time.perf_counter()
                if name.endswith(".mp4"):
                    orig, new = tmp_dir / "in.mp4", tmp_dir / "out.mp4"
                    orig.write_bytes(data)
                    reencode(orig, new, args.codec, args.crf, args.preset)
                    out = new.read_bytes()
                    note = ""
                    if args.verify:
                        main_view = name.count(".") == 1  # {key}.mp4, not {key}.<view>.mp4
                        note = ", " + compare(orig, new, main_view)
                    if len(out) >= len(data):
                        out, note = data, note + ", not smaller: original kept"
                elif name.endswith(".zst"):
                    out = zstd_compress(zstd.decompress(data), args.zstd_level)
                    if len(out) >= len(data):
                        out = data
                    note = ""
                else:
                    out, note = data, ""
                info = tarfile.TarInfo(name)
                info.size, info.mtime = len(out), m.mtime
                tout.addfile(info, io.BytesIO(out))
                total_in += len(data)
                total_out += len(out)
                print(f"  {name}: {mb(len(data))} -> {mb(len(out))} "
                      f"({len(out) / max(len(data), 1):.0%}, {time.perf_counter() - t0:.0f} s{note})",
                      flush=True)
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return total_in, total_out


def expand_tars(args: list[Path]) -> list[Path]:
    """Folders give their .tar files, and wildcards are expanded here: the Windows shells pass them as is."""
    tars = []
    for a in args:
        if a.is_dir():
            tars += sorted(a.glob("*.tar"))
        elif any(c in str(a) for c in "*?["):
            tars += sorted(Path(a.parent).glob(a.name))
        else:
            tars.append(a)
    if not tars:
        sys.exit("no .tar file found in " + " ".join(map(str, args)))
    return tars


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tars", nargs="+", type=Path, help=".tar files, wildcards or folders (e.g. recordings)")
    ap.add_argument("--out", type=Path, default=Path("recordings_compressed"), help="output folder")
    ap.add_argument("--codec", choices=sorted(CODECS), default="av1",
                    help="av1 (default: smallest, and faster than x265 slow) or hevc (more widely playable)")
    ap.add_argument("--crf", type=int, help="quality, lower = better and bigger "
                    f"(default: {', '.join(f'{c} {v[1]}' for c, v in CODECS.items())})")
    ap.add_argument("--preset", help="encoder speed (default: av1 4, hevc slow; "
                    "av1 2 / hevc veryslow squeeze a few %% more for much more time)")
    ap.add_argument("--zstd-level", type=int, default=22, help="telemetry zstd level (default 22)")
    ap.add_argument("--verify", action="store_true",
                    help="decode both versions and print frame count and PSNR (slower)")
    args = ap.parse_args()
    args.crf = CODECS[args.codec][1] if args.crf is None else args.crf
    args.preset = args.preset or CODECS[args.codec][2]
    ffmpeg_path()

    args.out.mkdir(parents=True, exist_ok=True)
    grand_in = grand_out = 0
    for src in expand_tars(args.tars):
        dst = args.out / src.name
        if dst.resolve() == src.resolve():
            sys.exit(f"{src}: output would overwrite the input, choose another --out")
        if dst.exists():
            print(f"== {src}: already done ({dst})")
            continue
        print(f"== {src} -> {dst} ({args.codec}, crf {args.crf}, preset {args.preset})", flush=True)
        t_in, t_out = compress_tar(src, dst, args)
        grand_in += t_in
        grand_out += t_out
        print(f"   {mb(t_in)} -> {mb(t_out)} ({t_out / max(t_in, 1):.0%})", flush=True)
    if grand_in:
        print(f"total: {mb(grand_in)} -> {mb(grand_out)} ({grand_out / grand_in:.0%})")


if __name__ == "__main__":
    main()
