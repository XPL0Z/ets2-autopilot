"""Record your own ETS2 driving sessions in the same format as ryangowe/ets2-dataset. Windows only.

Each session (15 to 90 s of continuous driving) is written into a WebDataset .tar shard as:
    {key}.mp4           main view, H.264 1920x1080 10 FPS (the same member as the dataset)
    {key}.bin.zst       one raw 32 KiB SCS telemetry block per frame, zstd-compressed
    {key}.json          session metadata (plugin_revid, sdk_version_*, hfov_deg, + extra keys)
    {key}.<view>.mp4    one extra video per extra view (front, left, right)
prepare.py only looks at the first three members, so the shards stay readable by it.

The main view is simply what is on screen, whatever camera you drive with. The views meant for
training are the extra ones (front, left, right: 3 x 120 deg = 360 deg around the truck) that
ETS2 renders in its multi-monitor mode. Each one is a rectangle of the captured screen, described
in a layout file:

    {
      "capture": {"monitor": 0},
      "views": {
        "main":        [0,    0,   1920, 1080],
        "front":       [1920, 0,    960,  540],
        "left":        [1920, 540,  960,  540],
        "right":       [2880, 540,  960,  540]
      },
      "hfov_deg": 71.0,
      "game_window": [0, 0, 3840, 1080]
    }

The extra views are drawn on a virtual monitor placed right of the real one, so the player sees
nothing different. ETS2 renders at most 4 multimon views (main + 3) and they follow the ACTIVE
camera: they are only valid in the interior camera (key 1). See layout.json for the setup used.
Rectangles are [x, y, width, height] relative to the capture area. "game_window" (optional, desktop
pixels) is where the ETS2 window must stay: the game shrinks it back to one monitor at startup and
on "multimon reload", so record.py moves it back (and cuts the current session) when it changes.
Without --layout, the whole primary monitor is recorded as the main view.

Modes:
    python record.py --check [--layout layout.json]   save check_layout.jpg (one frame with every
                                                       view outlined) and check_<view>.jpg
    python record.py [--layout layout.json]           record. F9 = start/stop, F10 = quit,
                                                       F11 = undo the last minute (after a crash)

F11 throws away everything recorded during the last --undo-seconds (60 s by default, wall clock):
the current session, and the sessions already written to the .tar during that time (the shard is
cut back). A session that started before that minute is shortened and kept if it still lasts at
least 15 s. Recording then stops: press F9 to start again once the truck is back on the road.

Requirements: the scs-telemetry.dll plugin (RenCloud/scs-sdk-plugin, revision 12), mss, zstandard
(only on Python <= 3.13), and
preferably ffmpeg on the PATH (H.264 like the dataset; otherwise falls back to OpenCV mp4v).
"""

import argparse
import ctypes
import json
import mmap
import queue
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

try:
    from compression import zstd  # stdlib since Python 3.14
except ImportError:  # Python <= 3.13: pip install zstandard
    import zstandard as zstd

import cv2
import numpy as np

FPS = 10
MAIN_SIZE = (1920, 1080)            # the dataset normalizes every frame to 1920x1080
MIN_SESSION_S, MAX_SESSION_S = 15, 90
SHARD_MAX_BYTES = 1_000_000_000     # ~1 GB per .tar, like the dataset

# SCS telemetry (RenCloud/scs-sdk-plugin, PLUGIN_REVID 12): same offsets as prepare.py / drive.py
TELEMETRY_NAME = "Local\\SCSTelemetry"
BLOCK = 32 * 1024
OFF_SDK_ACTIVE, OFF_PAUSED, OFF_REVID, OFF_TRUCK_F = 0, 4, 40, 948
OFF_SDK_MAJOR, OFF_SDK_MINOR = 44, 48   # scs_values.version_major / version_minor
EXPECTED_REVID = 12

VK_F9, VK_F10, VK_F11 = 0x78, 0x79, 0x7A


# ---------------------------------------------------------------- layout / capture

def load_layout(path: Path | None) -> dict:
    if path is None:
        return {"capture": {"monitor": 1}, "views": {"main": None}, "hfov_deg": 71.0}
    layout = json.loads(path.read_text())
    views = layout.get("views") or {}
    if "main" not in views:
        sys.exit(f"{path}: 'views' must contain a 'main' view (it becomes {{key}}.mp4)")
    for name in views:
        if not name.replace("_", "").isalnum():
            sys.exit(f"{path}: view name {name!r} must be letters, digits or _ (it goes in a file name)")
    layout.setdefault("capture", {"monitor": 1})
    layout.setdefault("hfov_deg", 71.0)
    return layout


class Screen:
    def __init__(self, layout: dict):
        import mss
        self.sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        cap = layout["capture"]
        self.area = self.sct.monitors[cap["monitor"]] if "monitor" in cap else \
            {k: int(cap[k]) for k in ("left", "top", "width", "height")}
        W, H = self.area["width"], self.area["height"]
        self.views = {}
        for name, rect in layout["views"].items():
            x, y, w, h = rect if rect is not None else (0, 0, W, H)
            if x < 0 or y < 0 or x + w > W or y + h > H:
                sys.exit(f"view {name!r} {rect} goes outside the capture area {W}x{H}")
            self.views[name] = (x, y, w - w % 2, h - h % 2)  # H.264 yuv420p needs even sizes
        mw, mh = self.views["main"][2:]
        if abs(mw / mh - 16 / 9) > 0.01:
            print(f"! main view {mw}x{mh} is not 16:9: it will be stretched to 1920x1080")

    def grab(self) -> dict[str, np.ndarray]:
        frame = np.asarray(self.sct.grab(self.area))[:, :, :3]  # BGRA -> BGR
        out = {}
        for name, (x, y, w, h) in self.views.items():
            img = frame[y:y + h, x:x + w]
            if name == "main" and (w, h) != MAIN_SIZE:
                img = cv2.resize(img, MAIN_SIZE, interpolation=cv2.INTER_AREA)
            out[name] = np.ascontiguousarray(img)
        return out


class GameWindow:
    """Keep the ETS2 window at the rectangle given by "game_window" in the layout.

    With a virtual monitor next to the real one, the game window must span both screens: the
    player sees the main view on the real screen, the extra views go to the virtual one. ETS2
    shrinks its window back to one monitor at startup and on "multimon reload", so it is put
    back in place whenever it moves."""

    def __init__(self, rect: list[int] | None):
        self.rect = rect
        self.user32 = ctypes.windll.user32 if rect else None

    def _find(self):
        import ctypes.wintypes as wt
        found = []

        @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def enum(h, _):
            buf = ctypes.create_unicode_buffer(256)
            self.user32.GetWindowTextW(h, buf, 256)
            if self.user32.IsWindowVisible(h) and buf.value.startswith("Euro Truck Simulator 2"):
                found.append(h)
            return True

        self.user32.EnumWindows(enum, 0)
        return found[0] if found else None

    def ensure(self) -> bool:
        """True if the window is in place. Otherwise move it back and return False."""
        if not self.rect:
            return True
        import ctypes.wintypes as wt
        h = self._find()
        if h is None:
            return False
        r = wt.RECT()
        self.user32.GetWindowRect(h, ctypes.byref(r))
        x, y, w, hh = self.rect
        if (r.left, r.top, r.right - r.left, r.bottom - r.top) == (x, y, w, hh):
            return True
        self.user32.SetWindowPos(h, 0, x, y, w, hh, 0x0040 | 0x0020 | 0x0010)  # SHOW|FRAMECHANGED|NOACTIVATE
        return False


# ---------------------------------------------------------------- telemetry

class Telemetry:
    def __init__(self):
        try:
            self.mm = mmap.mmap(-1, BLOCK, tagname=TELEMETRY_NAME, access=mmap.ACCESS_READ)
        except OSError:
            self.mm = None

    def block(self) -> bytes | None:
        """Raw copy of the shared memory, or None if the plugin is missing or inactive."""
        if self.mm is None:
            return None
        b = self.mm[:BLOCK]
        if b[OFF_SDK_ACTIVE] == 0 or struct.unpack_from("<I", b, OFF_REVID)[0] != EXPECTED_REVID:
            return None
        return b


def paused(block: bytes) -> bool:
    return block[OFF_PAUSED] != 0


def speed_kmh(block: bytes) -> float:
    return struct.unpack_from("<f", block, OFF_TRUCK_F)[0] * 3.6


# ---------------------------------------------------------------- video writer

class VideoWriter:
    """H.264 yuv420p through ffmpeg (like the dataset), or OpenCV mp4v if ffmpeg is missing."""

    def __init__(self, path: Path, size: tuple[int, int]):
        self.size = size
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            self.proc = subprocess.Popen(
                [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
                stdin=subprocess.PIPE,
                # no console window popping over the game
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.cv = None
        else:
            self.proc = None
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
            if not self.cv.isOpened():
                sys.exit(f"cannot open a video writer for {path}: install ffmpeg")
        # encode in a background thread so the capture loop keeps its 100 ms grid
        self.queue: queue.Queue = queue.Queue(maxsize=8 * FPS)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while (img := self.queue.get()) is not None:
            if self.proc:
                self.proc.stdin.write(img.tobytes())
            else:
                self.cv.write(img)

    def write(self, img: np.ndarray):
        self.queue.put(img)  # blocks only if the encoder falls ~8 s behind

    def close(self):
        self.queue.put(None)
        self.thread.join()
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.cv.release()


def trim_video(path: Path, frames: int):
    """Keep only the first `frames` frames of a finished video (re-encoded, so the cut is exact)."""
    tmp = path.with_name("trim_" + path.name)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(path), "-frames:v", str(frames),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-r", str(FPS), str(tmp)],
                       check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        cap = cv2.VideoCapture(str(path))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
        for _ in range(frames):
            ok, img = cap.read()
            if not ok:
                break
            out.write(img)
        cap.release()
        out.release()
    tmp.replace(path)


# ---------------------------------------------------------------- session / shards

class Session:
    """One continuous driving segment: one frame per view and one telemetry block per tick."""

    def __init__(self, tmp_root: Path, sizes: dict[str, tuple[int, int]], meta: dict):
        self.key = f"session_{time.strftime('%Y%m%d_%H%M%S')}_{time.perf_counter_ns()}"
        self.dir = Path(tempfile.mkdtemp(prefix=self.key + "_", dir=tmp_root))
        self.meta = meta
        self.writers = {name: VideoWriter(self.dir / self.member(name), size) for name, size in sizes.items()}
        self.blocks: list[bytes] = []
        self.times: list[float] = []    # time.monotonic() of each frame, for F11
        self.finished = False
        self.shard: tuple[int, int] | None = None  # (shard index, offset) once written to a .tar

    def member(self, view: str) -> str:
        return f"{self.key}.mp4" if view == "main" else f"{self.key}.{view}.mp4"

    @property
    def seconds(self) -> float:
        return len(self.blocks) / FPS

    def add(self, frames: dict[str, np.ndarray], block: bytes):
        for name, w in self.writers.items():
            w.write(frames[name])
        self.blocks.append(block)
        self.times.append(time.monotonic())

    def finish(self):
        if not self.finished:
            for w in self.writers.values():
                w.close()
            self.finished = True

    def discard(self):
        self.finish()
        shutil.rmtree(self.dir, ignore_errors=True)

    def frames_before(self, t: float) -> int:
        return sum(1 for x in self.times if x < t)

    def trim(self, frames: int) -> list[Path] | None:
        """Keep only the first `frames` frames, then close() again."""
        self.finish()
        if frames < len(self.blocks) and frames >= MIN_SESSION_S * FPS:
            for v in self.writers:
                trim_video(self.dir / self.member(v), frames)
        del self.blocks[frames:], self.times[frames:]
        return self.close()

    def close(self) -> list[Path] | None:
        """Finish the files. Returns them, or None (and deletes them) if the session is too short."""
        self.finish()
        if self.seconds < MIN_SESSION_S:
            shutil.rmtree(self.dir, ignore_errors=True)
            return None
        tel = self.dir / f"{self.key}.bin.zst"
        tel.write_bytes(zstd.compress(b"".join(self.blocks)))
        first = self.blocks[0]
        meta = {"plugin_revid": EXPECTED_REVID,
                "sdk_version_major": struct.unpack_from("<I", first, OFF_SDK_MAJOR)[0],
                "sdk_version_minor": struct.unpack_from("<I", first, OFF_SDK_MINOR)[0],
                **self.meta}
        js = self.dir / f"{self.key}.json"
        js.write_text(json.dumps(meta, separators=(",", ":")))
        # same member order as the dataset: mp4, bin.zst, json, then the extra views
        return [self.dir / self.member("main"), tel, js] + \
               [self.dir / self.member(v) for v in self.writers if v != "main"]


class ShardWriter:
    """Append sessions to ets2-own-<start>-NNNNNN.tar, starting a new shard past ~1 GB."""

    def __init__(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir, self.prefix, self.index = out_dir, f"ets2-own-{time.strftime('%Y%m%d_%H%M%S')}", 0

    @property
    def path(self) -> Path:
        return self.out_dir / f"{self.prefix}-{self.index:06d}.tar"

    def shard_path(self, index: int) -> Path:
        return self.out_dir / f"{self.prefix}-{index:06d}.tar"

    def add(self, files: list[Path]) -> tuple[int, int]:
        """Append the files. Returns (shard index, offset of the first member) for cut_back()."""
        if self.path.exists() and self.path.stat().st_size > SHARD_MAX_BYTES:
            self.index += 1
        with tarfile.open(self.path, "a", format=tarfile.USTAR_FORMAT) as tar:
            offset = tar.offset
            for f in files:
                tar.add(f, arcname=f.name)
        return self.index, offset

    def cut_back(self, index: int, offset: int):
        """Remove everything written from (index, offset) on, so the next add() goes there."""
        for i in range(index + 1, self.index + 1):
            self.shard_path(i).unlink(missing_ok=True)
        path = self.shard_path(index)
        if offset == 0:
            path.unlink(missing_ok=True)
        elif path.exists():
            with open(path, "r+b") as f:
                f.truncate(offset)
                f.seek(offset)
                f.write(b"\0" * 2 * tarfile.BLOCKSIZE)  # end-of-archive marker
        self.index = index


# ---------------------------------------------------------------- modes

def key_pressed(vk: int) -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x1)


def run_check(args):
    layout = load_layout(args.layout)
    screen = Screen(layout)
    if not GameWindow(layout.get("game_window")).ensure():
        print("game window moved back to", layout["game_window"])
    print("capturing in 3 s: switch to the game window...")
    time.sleep(3)
    full = np.asarray(screen.sct.grab(screen.area))[:, :, :3].copy()
    for name, (x, y, w, h) in screen.views.items():
        cv2.rectangle(full, (x, y), (x + w, y + h), (0, 0, 255), 4)
        cv2.putText(full, name, (x + 10, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    scale = 1920 / full.shape[1]
    cv2.imwrite("check_layout.jpg", cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    for name, img in screen.grab().items():
        cv2.imwrite(f"check_{name}.jpg", img)
    print("wrote check_layout.jpg (red = recorded views) and check_<view>.jpg")


def run_record(args):
    layout = load_layout(args.layout)
    screen = Screen(layout)
    tel = Telemetry()
    if tel.block() is None:
        sys.exit("telemetry unavailable: install scs-telemetry.dll (revision 12) and load a game")
    sizes = {n: (MAIN_SIZE if n == "main" else (w, h)) for n, (x, y, w, h) in screen.views.items()}
    meta = {"hfov_deg": float(layout["hfov_deg"]), "camera": "any", "views": sorted(sizes),
            "view_fov_deg": layout.get("view_fov_deg", {}),
            "lane_assist": args.lane_assist, "source": "record.py"}
    shards = ShardWriter(args.out)
    tmp_root = args.out / "_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    print(f"views: {', '.join(f'{n} {w}x{h}' for n, (w, h) in sizes.items())}")
    print(f"video: {'ffmpeg H.264' if shutil.which('ffmpeg') else 'OpenCV mp4v (ffmpeg not found)'}")
    print("\nReady. Drive with any camera. Lane assist should be OFF.")
    print(f"  F9  = start / stop recording     F10 = quit     "
          f"F11 = undo the last {args.undo_seconds:.0f} s (crash)\n")

    recording, session, saved = False, None, 0
    recent: list[Session] = []  # sessions written to a shard less than undo_seconds ago
    period = 1.0 / FPS

    def end_session(reason: str):
        nonlocal session, saved
        if session is None:
            return
        s, session = session, None
        files = s.close()
        if files is None:
            print(f"\n  session dropped ({s.seconds:.1f} s < {MIN_SESSION_S} s, {reason})")
        else:
            s.shard = shards.add(files)
            recent.append(s)  # its files stay in _tmp while F11 can still cut it
            saved += 1
            print(f"\n  session {s.key}: {s.seconds:.1f} s -> {shards.path.name} ({reason})")

    def forget_old_sessions():
        while recent and recent[0].times[-1] < time.monotonic() - args.undo_seconds:
            shutil.rmtree(recent.pop(0).dir, ignore_errors=True)

    def undo():
        """F11: remove the last undo_seconds of recording, saved or not."""
        nonlocal session, saved
        cutoff = time.monotonic() - args.undo_seconds
        hit = [s for s in recent if s.times[-1] >= cutoff]
        if session is not None:
            hit.append(session)
            session = None
        if not hit:
            print("\n  F11: nothing recorded in the last minute")
            return
        written = [s for s in hit if s.shard is not None]
        if written:  # they are the last members of the shards: cut back to the oldest one
            shards.cut_back(*written[0].shard)
            saved -= len(written)
            for s in written:
                recent.remove(s)
        removed = 0.0
        for s in hit:
            before = s.seconds
            files = s.trim(s.frames_before(cutoff))
            if files is None:
                removed += before
                print(f"\n  F11: session {s.key} removed ({before:.1f} s)")
                continue
            removed += before - s.seconds
            s.shard = shards.add(files)
            recent.append(s)
            saved += 1
            print(f"\n  F11: session {s.key} cut to {s.seconds:.1f} s -> {shards.path.name}")
        print(f"  F11: {removed:.1f} s of recording thrown away")

    key_pressed(VK_F9), key_pressed(VK_F10), key_pressed(VK_F11)  # clear the key state
    if args.seconds:
        recording = True
        print(f"recording for {args.seconds:.0f} s (no hotkeys needed)")
    t_end = time.perf_counter() + args.seconds if args.seconds else None
    next_tick = time.perf_counter()
    late = tick = 0
    window = GameWindow(layout.get("game_window"))
    try:
        while True:
            tick += 1
            if key_pressed(VK_F10) or (t_end and time.perf_counter() >= t_end):
                break
            if key_pressed(VK_F9):
                recording = not recording
                if not recording:
                    end_session("stopped")
                print(f"\nrecording {'ON' if recording else 'off'}")
            if key_pressed(VK_F11):
                undo()
                if recording:
                    recording = False
                    print("recording off: press F9 when the truck is back on the road")
            forget_old_sessions()

            block = tel.block()
            if tick % FPS == 0 and not window.ensure():
                end_session("game window moved back in place")
            elif block is None or paused(block):
                end_session("game paused" if block else "telemetry lost")
            elif recording:
                frames = screen.grab()
                if session is None:
                    session = Session(tmp_root, sizes, meta)
                session.add(frames, block)
                if session.seconds >= MAX_SESSION_S:
                    end_session(f"{MAX_SESSION_S} s reached")

            state = "REC" if session else ("rec" if recording else "off")
            dur = session.seconds if session else 0.0
            spd = speed_kmh(block) if block else float("nan")
            print(f"\r{state} {dur:5.1f} s | {spd:5.1f} km/h | saved {saved} | late ticks {late} ",
                  end="", flush=True)

            # fixed 100 ms grid: one frame + one telemetry block per tick, so they stay 1:1
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                late += 1
                next_tick = time.perf_counter()
    finally:
        end_session("quit")
        shutil.rmtree(tmp_root, ignore_errors=True)
        print(f"\n{saved} session(s) saved in {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="save one frame with the views outlined")
    ap.add_argument("--layout", type=Path, help="JSON file describing the capture area and the views")
    ap.add_argument("--out", type=Path, default=Path("recordings"), help="folder for the .tar shards")
    ap.add_argument("--seconds", type=float, default=0,
                    help="start recording at once and quit after this many seconds (no hotkeys)")
    ap.add_argument("--undo-seconds", type=float, default=60,
                    help="how much F11 throws away (default: the last 60 s)")
    ap.add_argument("--lane-assist", action="store_true",
                    help="say that lane assist was ON (stored in the metadata; it should be off)")
    args = ap.parse_args()

    if sys.platform != "win32":
        sys.exit("record.py only works on Windows (screen capture + SCS shared memory)")
    if args.check:
        run_check(args)
    else:
        run_record(args)


if __name__ == "__main__":
    main()
