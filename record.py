"""Record your own ETS2 driving sessions in the same format as ryangowe/ets2-dataset. Windows only.

Each session (15 to 90 s of continuous driving) is written into a WebDataset .tar shard as:
    {key}.mp4           main view, H.264 1920x1080 10 FPS (the same member as the dataset)
    {key}.bin.zst       one raw 32 KiB SCS telemetry block per frame, zstd-compressed
    {key}.json          session metadata (plugin_revid, sdk_version_*, hfov_deg, + extra keys)
    {key}.<view>.mp4    one extra video per extra view (front, left, right)
prepare.py only looks at the first three members, so the shards stay readable by it.

The main view is simply what is on screen. Drive in the interior camera (key 1): ETS2 does not tell
which camera is active (not in the telemetry either), so nothing pauses the recording for you. Press
F9 to stop before switching camera, and F9 again once back in the interior camera.

Only gamepad or wheel driving is recorded: keyboard steering jumps straight between 0 and +-1, which
makes poor steering labels. The raw steering input in the telemetry tells them apart (see
InputCheck): a session is cut at the first key press and recording resumes once the stick or wheel
moves again. The views meant for
training are the extra ones (front, left, right: 3 x 120 deg = 360 deg around the truck) that
ETS2 renders in its multi-monitor mode. Each one is a rectangle of the captured screen, described
in a layout file:

    {
      "capture": {"left": 0, "top": 0, "width": 3840, "height": 1080},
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
"capture" is a rectangle in desktop pixels (the primary screen's top-left corner is always 0, 0),
or {"monitor": n} for an mss monitor (0 = every screen, "primary" = the primary screen). With a
rectangle, the PC's other screens are not captured and cannot shift the views.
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
OFF_WIPERS = 1577       # truck_b.wipers (bool)
OFF_BLINKER = 1578      # truck_b.blinkerLeftActive, blinkerRightActive (lever, bool each)
OFF_HAZARD = 1588       # truck_b.lightsHazard (bool)
EXPECTED_REVID = 12

VK_F9, VK_F10, VK_F11 = 0x78, 0x79, 0x7A


# ---------------------------------------------------------------- layout / capture

def load_layout(path: Path | None) -> dict:
    if path is None:
        return {"capture": {"monitor": "primary"}, "views": {"main": None}, "hfov_deg": 71.0}
    layout = json.loads(path.read_text())
    views = layout.get("views") or {}
    if "main" not in views:
        sys.exit(f"{path}: 'views' must contain a 'main' view (it becomes {{key}}.mp4)")
    for name in views:
        if not name.replace("_", "").isalnum():
            sys.exit(f"{path}: view name {name!r} must be letters, digits or _ (it goes in a file name)")
    layout.setdefault("capture", {"monitor": "primary"})
    layout.setdefault("hfov_deg", 71.0)
    return layout


def primary_monitor(sct) -> dict:
    """The primary screen. On Windows its top-left corner is always (0, 0); mss lists the screens
    in the system's order, which does not always start with the primary one."""
    return next((m for m in sct.monitors[1:] if (m["left"], m["top"]) == (0, 0)), sct.monitors[1])


class Screen:
    def __init__(self, layout: dict):
        import mss
        self.sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        cap = layout["capture"]
        if "monitor" not in cap:
            self.area = {k: int(cap[k]) for k in ("left", "top", "width", "height")}
        elif cap["monitor"] == "primary":
            self.area = primary_monitor(self.sct)
        else:
            self.area = self.sct.monitors[cap["monitor"]]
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


def blinker(block: bytes) -> str:
    """Turn signal lever: "left", "right", "hazard" or "" (recorded in the raw block anyway)."""
    if block[OFF_HAZARD]:
        return "hazard"
    return "left" if block[OFF_BLINKER] else ("right" if block[OFF_BLINKER + 1] else "")


# ---------------------------------------------------------------- input device and settings

# controls.sii constants that change how the stick or wheel becomes the steering label
STEER_CONSTANTS = ("c_steer_dz", "c_steer_func", "c_jisteer", "c_rsteersens", "c_asteersens", "c_relatsteer",
                   "c_mousesteer", "c_msens", "c_throt_dz", "c_brake_dz", "c_ff_enabled", "c_ff_gain")
STEER_CONFIG = ("g_steer_autocenter", "g_steer_anim_range")  # config_local.cfg


def documents_dir() -> Path:
    """The user's Documents folder, wherever Windows put it (it may be moved to OneDrive)."""
    if sys.platform == "win32":
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0:  # CSIDL_PERSONAL
            return Path(buf.value)
    return Path.home() / "Documents"


def input_settings(game_dir: Path | None = None) -> dict:
    """Steering device and settings of the ETS2 profile used last, for the session metadata.

    Recordings from different players can then be told apart, filtered or balanced. The profile is
    the one whose controls.sii was written last (backup folders are skipped). "device_guess" is
    derived from the steering binding: gamepad (Steam Input / XInput), directinput (a wheel or
    a gamepad), mouse or keyboard."""
    import re
    game_dir = game_dir or documents_dir() / "Euro Truck Simulator 2"
    files = [p for d in ("profiles", "steam_profiles") for p in (game_dir / d).glob("*/controls.sii")]
    if not files:
        return {"error": f"no controls.sii under {game_dir}"}
    controls = max(files, key=lambda p: p.stat().st_mtime)
    devices, inputs, constants = {}, {}, {}
    for line in controls.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r'"(device|input|constant) (\S+) (.*)"\s*$', line)
        if not m:
            continue
        kind, name, value = m.group(1), m.group(2), m.group(3).strip("`")
        if kind == "device" and value:
            devices[name] = value
        elif kind == "input":
            inputs[name] = value
        elif name in STEER_CONSTANTS:
            constants[name] = float(value)
    config = {}
    cfg = controls.parent / "config_local.cfg"
    if cfg.exists():
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r'\s*uset (\S+) "(.*)"', line)
            if m and m.group(1) in STEER_CONFIG:
                config[m.group(1)] = m.group(2)
    axis = inputs.get("j_steer", "")
    device = devices.get(axis.split(".")[0], "") if axis else ""
    if constants.get("c_mousesteer"):
        guess = "mouse"
    elif not device:
        guess = "keyboard"
    elif "steam" in device or "xinput" in device.lower():
        guess = "gamepad"
    elif device.startswith("di8"):
        guess = "directinput"
    else:
        guess = "joystick"
    return {"device_guess": guess, "steer_axis": axis, "steer_device": device, "devices": devices,
            "profile": controls.parent.name, "steering": constants, "config": config}


def user_steer(block: bytes) -> float:
    """truck.input.steering: the raw steering input, before the game smooths it (userSteer)."""
    return struct.unpack_from("<f", block, OFF_TRUCK_F + 8)[0]


class InputCheck:
    """Keyboard or analog (gamepad, wheel) steering, from the raw steering input.

    The SCS SDK documents that a digital input (keyboard) makes truck.input.steering jump straight
    to +-1 and back, while an analog one goes through the values in between. Keyboard driving gives
    step-shaped labels, so only analog driving is recorded:
      - a jump 0 <-> +-1 or +1 <-> -1 within one tick means keyboard, at once;
      - 3 values strictly between 0 and 1 within 3 s (and no jump since) means analog.
    Otherwise the mode stays as it was; it starts "unknown" (not recorded) until the first analog
    values. A very fast flick of a gamepad stick can look like a key press: recording then pauses
    until the stick is moved again, which is the safe side."""

    def __init__(self):
        self.mode = "unknown"
        self.prev = 0.0
        self.mids: list[bool] = []

    def update(self, steer: float) -> str:
        a, p = abs(steer), abs(self.prev)
        jump = (p < 0.01 and a >= 0.99) or (p >= 0.99 and a < 0.01) or (p >= 0.99 and a >= 0.99 and steer * self.prev < 0)
        self.prev = steer
        if jump:
            self.mode, self.mids = "keyboard", []
            return self.mode
        self.mids = (self.mids + [0.01 < a < 0.99])[-3 * FPS:]
        if sum(self.mids) >= 3:
            self.mode = "analog"
        return self.mode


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


def grab_check(screen: Screen) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """One capture with every view outlined in red (scaled to 1920 wide), and the views
    themselves. Also written to check_layout.jpg and check_<view>.jpg."""
    full = np.asarray(screen.sct.grab(screen.area))[:, :, :3].copy()
    for name, (x, y, w, h) in screen.views.items():
        cv2.rectangle(full, (x, y), (x + w, y + h), (0, 0, 255), 4)
        cv2.putText(full, name, (x + 10, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    scale = 1920 / full.shape[1]
    full = cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite("check_layout.jpg", full)
    views = screen.grab()
    for name, img in views.items():
        cv2.imwrite(f"check_{name}.jpg", img)
    return full, views


def run_check(args):
    layout = load_layout(args.layout)
    screen = Screen(layout)
    if not GameWindow(layout.get("game_window")).ensure():
        print("game window moved back to", layout["game_window"])
    print("capturing in 3 s: switch to the game window...")
    time.sleep(3)
    grab_check(screen)
    print("wrote check_layout.jpg (red = recorded views) and check_<view>.jpg")


class Recorder:
    """The recording loop, shared by the command line and the setup window.

    run() blocks (call it from a thread in a GUI). start(), stop(), toggle() and quit() can be
    called from any thread; F9 (start/stop), F10 (quit) and F11 (undo the last undo_seconds) work too
    while the game has the focus.
    status() is a snapshot for display, and every session event goes to `log`."""

    def __init__(self, layout_path: Path | None, out: Path, lane_assist: bool = False,
                 undo_seconds: float = 60, log=lambda msg: print("\n  " + msg)):
        self.layout = load_layout(layout_path)
        self.screen = Screen(self.layout)
        self.tel = Telemetry()
        if self.tel.block() is None:
            raise RuntimeError("telemetry unavailable: install scs-telemetry.dll (revision 12) and load a game")
        self.sizes = {n: (MAIN_SIZE if n == "main" else (w, h)) for n, (x, y, w, h) in self.screen.views.items()}
        self.meta = {"hfov_deg": float(self.layout["hfov_deg"]), "camera": "interior", "views": sorted(self.sizes),
                     "view_fov_deg": self.layout.get("view_fov_deg", {}),
                     "view_angles": self.layout.get("view_angles", {}),
                     "lane_assist": lane_assist, "input": "analog", "source": "record.py"}
        self.out, self.log = out, log
        self.shards = ShardWriter(out)
        self.tmp_root = out / "_tmp"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.recording, self.session = False, None
        self.saved = self.dropped = self.late = 0
        self.saved_s = 0.0
        self.undo_seconds = undo_seconds
        self.recent: list[Session] = []  # sessions written to a shard less than undo_seconds ago
        self.game = "starting"   # driving / paused / telemetry lost
        self.speed = float("nan")
        self.blinker = ""
        self.wipers = False
        self.input = InputCheck()
        self._toggle = threading.Event()
        self._quit = threading.Event()

    # ---- controls, from any thread
    def toggle(self):
        self._toggle.set()

    def start(self):
        if not self.recording:
            self.toggle()

    def stop(self):
        if self.recording:
            self.toggle()

    def quit(self):
        self._quit.set()

    def set_lane_assist(self, on: bool):
        self.meta["lane_assist"] = bool(on)  # from the next session on

    def status(self) -> dict:
        s, shard = self.session, self.shards.path
        return {"state": "REC" if s else ("rec" if self.recording else "off"), "recording": self.recording,
                "session_s": s.seconds if s else 0.0, "saved": self.saved, "saved_s": self.saved_s,
                "dropped": self.dropped, "late": self.late, "game": self.game, "speed_kmh": self.speed,
                "blinker": self.blinker, "wipers": self.wipers,
                "input": self.input.mode,
                "shard": shard.name, "shard_mb": shard.stat().st_size / 1e6 if shard.exists() else 0.0}

    # ---- loop
    def _end_session(self, reason: str):
        if self.session is None:
            return
        s, self.session = self.session, None
        files = s.close()
        if files is None:
            self.dropped += 1
            self.log(f"session dropped ({s.seconds:.1f} s < {MIN_SESSION_S} s, {reason})")
        else:
            self._keep(s, files)
            self.log(f"session {s.key}: {s.seconds:.1f} s -> {self.shards.path.name} ({reason})")

    def _keep(self, s: Session, files: list[Path]):
        s.shard = self.shards.add(files)
        self.recent.append(s)  # its files stay in _tmp while F11 can still cut it
        self.saved += 1
        self.saved_s += s.seconds

    def _forget_old_sessions(self):
        while self.recent and self.recent[0].times[-1] < time.monotonic() - self.undo_seconds:
            shutil.rmtree(self.recent.pop(0).dir, ignore_errors=True)

    def _undo(self):
        """F11: remove the last undo_seconds of recording, saved or not."""
        cutoff = time.monotonic() - self.undo_seconds
        written = [s for s in self.recent if s.times[-1] >= cutoff]
        hit = written + ([self.session] if self.session else [])
        self.session = None
        if not hit:
            self.log(f"F11: nothing recorded in the last {self.undo_seconds:.0f} s")
            return
        if written:  # they are the last members of the shards: cut back to the oldest one
            self.shards.cut_back(*written[0].shard)
            self.recent = [s for s in self.recent if s not in written]
            self.saved -= len(written)
            self.saved_s -= sum(s.seconds for s in written)
        removed = 0.0
        for s in hit:
            before = s.seconds
            files = s.trim(s.frames_before(cutoff))
            if files is None:
                removed += before
                self.log(f"F11: session {s.key} removed ({before:.1f} s)")
                continue
            removed += before - s.seconds
            self._keep(s, files)
            self.log(f"F11: session {s.key} cut to {s.seconds:.1f} s -> {self.shards.path.name}")
        self.log(f"F11: {removed:.1f} s of recording thrown away")

    def run(self, seconds: float = 0, on_tick=None):
        """Record until quit(), F10, or `seconds` (then recording starts at once). on_tick(status)
        is called every 100 ms."""
        key_pressed(VK_F9), key_pressed(VK_F10), key_pressed(VK_F11)  # clear the key state
        if seconds:
            self.recording = True
        t_end = time.perf_counter() + seconds if seconds else None
        period = 1.0 / FPS
        next_tick = time.perf_counter()
        tick = 0
        window = GameWindow(self.layout.get("game_window"))
        try:
            while not self._quit.is_set():
                tick += 1
                if key_pressed(VK_F10) or (t_end and time.perf_counter() >= t_end):
                    break
                if key_pressed(VK_F9) or self._toggle.is_set():
                    self._toggle.clear()
                    self.recording = not self.recording
                    if not self.recording:
                        self._end_session("stopped")
                    self.log(f"recording {'ON' if self.recording else 'off'}")
                if key_pressed(VK_F11):
                    self._undo()
                    if self.recording:
                        self.recording = False
                        self.log("recording off: press F9 when the truck is back on the road")
                self._forget_old_sessions()

                block = self.tel.block()
                self.game = "telemetry lost" if block is None else ("paused" if paused(block) else "driving")
                self.speed = speed_kmh(block) if block else float("nan")
                self.blinker = blinker(block) if block else ""
                self.wipers = bool(block and block[OFF_WIPERS])
                if block is not None and not paused(block):
                    before = self.input.mode
                    if self.input.update(user_steer(block)) != before:
                        self.log(f"steering input: {self.input.mode}")
                if tick % FPS == 0 and not window.ensure():
                    self._end_session("game window moved back in place")
                elif block is None or paused(block):
                    self._end_session("game paused" if block else "telemetry lost")
                elif self.input.mode != "analog":
                    self._end_session("keyboard steering")
                elif self.recording:
                    frames = self.screen.grab()
                    if self.session is None:
                        # re-read at each session: the player may change the controls in between
                        self.session = Session(self.tmp_root, self.sizes,
                                               {**self.meta, "input_device": input_settings()})
                    self.session.add(frames, block)
                    if self.session.seconds >= MAX_SESSION_S:
                        self._end_session(f"{MAX_SESSION_S} s reached")
                if on_tick:
                    on_tick(self.status())

                # fixed 100 ms grid: one frame + one telemetry block per tick, so they stay 1:1
                next_tick += period
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    self.late += 1
                    next_tick = time.perf_counter()
        finally:
            self.recording = False
            self._end_session("quit")
            shutil.rmtree(self.tmp_root, ignore_errors=True)


def run_record(args):
    try:
        rec = Recorder(args.layout, args.out, args.lane_assist, args.undo_seconds)
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"views: {', '.join(f'{n} {w}x{h}' for n, (w, h) in rec.sizes.items())}")
    print(f"video: {'ffmpeg H.264' if shutil.which('ffmpeg') else 'OpenCV mp4v (ffmpeg not found)'}")
    dev = input_settings()
    print(f"steering: {dev.get('device_guess', '?')} ({dev.get('steer_device') or dev.get('error', '')}), "
          f"profile settings: {dev.get('steering', {})}")
    print("\nReady. Drive in the interior camera (key 1). Lane assist should be OFF.")
    print("Press F9 to stop BEFORE switching to another camera: nothing detects it for you.")
    print("Steer with a gamepad or wheel: keyboard steering pauses the recording.")
    print("  F9  = start / stop recording     F10 = quit     "
          f"F11 = undo the last {args.undo_seconds:.0f} s (crash)\n")
    if args.seconds:
        print(f"recording for {args.seconds:.0f} s (no hotkeys needed)")

    def show(st):
        print(f"\r{st['state']} {st['session_s']:5.1f} s | {st['speed_kmh']:5.1f} km/h | input {st['input']:8s} "
              f"| {st['blinker'] or '-':6} {'wipers' if st['wipers'] else '':6} | saved {st['saved']} "
              f"| late ticks {st['late']} ", end="", flush=True)

    rec.run(args.seconds, on_tick=show)
    print(f"\n{rec.saved} session(s) saved in {args.out}")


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
