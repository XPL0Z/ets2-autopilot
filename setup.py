"""Setup assistant for record.py: checks and fixes every step of docs/recording.md, in a window,
and records from that window.

    python setup.py                 open the setup and recording window (Windows)
    python setup.py --check         print the status of every setup step and exit
    python setup.py --fix all       fix every step that needs it (or: --fix plugin config ...)
    python setup.py --undo          back to normal play: game settings restored, virtual screen off
    python setup.py --remove-virtual   uninstall the virtual screen driver (admin)

Each step is "ok", "missing", "wrong" or "unknown" (cannot be checked yet, e.g. the game is not
running), with a short message, and most have a one-click fix. Fixes are idempotent, say what they
changed, and keep a backup of the game files they edit (config.cfg.bak, multimon_config.sii.bak).

The window re-checks when it gets the focus, shows the game's live state (telemetry, pause, window
position) and can capture one frame with the views outlined, like `record.py --check`. While it is
open, it also keeps in place what depends on the screens (a screen plugged or unplugged, the game
shrinking its window at startup): the virtual screen's size and place, layout.json and the game
window. It never turns the virtual screen on and never edits the game files on its own.

Its "Recording" box runs record.py's Recorder in the background: a start/stop button (F9/F10/F11 keep
working in game), the live state (recording, session length, game paused or not, sessions kept and
dropped, current .tar size), the session events, the lane assist flag and the recordings folder.
Sessions go to recordings/ next to this file. Closing the window saves the current session first.

Only the standard library is needed to run the checks and open the window: the packages that
record.py needs are among the things being checked.
"""

import argparse
import ctypes
import hashlib
import importlib.util
import io
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
LAYOUT = HERE / "layout.json"
REC_DIR = HERE / "recordings"
MULTIMON = HERE / "multimon_config.sii"

ETS2_APPID = "227300"
ETS2_DIR = "Euro Truck Simulator 2"
ETS2_EXE = "eurotrucks2.exe"
PLUGIN = Path("bin", "win_x64", "plugins", "scs-telemetry.dll")
PLUGIN_URL = "https://github.com/RenCloud/scs-sdk-plugin/releases/download/V.1.12.1/release_v_1_12_1.zip"
PLUGIN_MEMBER = "release_v_1_12_1/Win64/scs-telemetry.dll"
PLUGIN_SHA256 = "1d03dbc7a975e72203c60a7b9998021ceb8800b836bf28a131279979ad386cd4"
FFMPEG_LINKS = Path(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Links")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# SCS telemetry shared memory (same offsets as record.py)
TELEMETRY_NAME = "Local\\SCSTelemetry"
BLOCK = 32 * 1024
OFF_SDK_ACTIVE, OFF_PAUSED, OFF_REVID, OFF_TRUCK_F = 0, 4, 40, 948
EXPECTED_REVID = 12

WINDOWS = sys.platform == "win32"


class FixError(Exception):
    pass


@dataclass
class Check:
    key: str
    title: str
    status: str  # ok / missing / wrong / unknown
    message: str
    fix: Callable[[], str] | None = None  # offered when the status is missing or wrong
    fix_label: str = "Fix"


# ---------------------------------------------------------------- Windows helpers

if WINDOWS:
    import ctypes.wintypes as wt
    import winreg

    import setup_display as sd

    try:  # physical pixels, as mss and the game see them
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


def documents_dir() -> Path:
    if WINDOWS:
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0:  # CSIDL_PERSONAL
            return Path(buf.value)
    return Path.home() / "Documents"


def ets2_profile_dir() -> Path:
    return documents_dir() / ETS2_DIR


def _reg(root, path: str, name: str) -> str | None:
    try:
        with winreg.OpenKey(root, path) as k:
            return str(winreg.QueryValueEx(k, name)[0])
    except OSError:
        return None


def find_ets2() -> Path | None:
    """Game folder, from the Steam libraries or the uninstall entry of the Steam app."""
    if not WINDOWS:
        return None
    candidates = []
    loc = _reg(winreg.HKEY_LOCAL_MACHINE,
               rf"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Steam App {ETS2_APPID}", "InstallLocation")
    if loc:
        candidates.append(Path(loc))
    steam = _reg(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath") or \
        _reg(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath")
    if steam:
        libs = [Path(steam)]
        vdf = Path(steam) / "steamapps" / "libraryfolders.vdf"
        if vdf.exists():
            text = vdf.read_text(encoding="utf-8", errors="replace")
            libs += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', text)]
        candidates += [lib / "steamapps" / "common" / ETS2_DIR for lib in libs]
    for c in candidates:
        if (c / "bin" / "win_x64").is_dir():
            return c
    return None


def game_running() -> bool:
    if not WINDOWS:
        return False
    out = subprocess.run(["tasklist", "/fi", f"imagename eq {ETS2_EXE}", "/nh"], capture_output=True,
                         text=True, errors="replace", creationflags=NO_WINDOW).stdout
    return ETS2_EXE in out.lower()


def _game_hwnd():
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def enum(h, _):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(h, buf, 256)
        if user32.IsWindowVisible(h) and buf.value.startswith(ETS2_DIR):
            found.append(h)
        return True

    user32.EnumWindows(enum, 0)
    return found[0] if found else None


def game_window_rect() -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the ETS2 window, or None if the game is not running."""
    if not WINDOWS:
        return None
    h = _game_hwnd()
    if h is None:
        return None
    r = wt.RECT()
    ctypes.windll.user32.GetWindowRect(h, ctypes.byref(r))
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def place_game_window(rect: list[int]) -> bool:
    """Move the ETS2 window to rect (x, y, w, h), like record.py does. False if the game is not running."""
    h = _game_hwnd()
    if h is None:
        return False
    x, y, w, hh = rect
    ctypes.windll.user32.SetWindowPos(h, 0, x, y, w, hh, 0x0040 | 0x0020 | 0x0010)  # SHOW|FRAMECHANGED|NOACTIVATE
    return True


@dataclass
class GameState:
    telemetry: bool        # plugin loaded and sending data
    revid: int | None
    paused: bool
    speed_kmh: float


def read_telemetry() -> GameState | None:
    """None when the shared memory cannot be opened. Opening it creates an empty one if the game
    is not running, so "telemetry" (the plugin's sdk_active flag) is what says the data is live."""
    if not WINDOWS:
        return None
    try:
        mm = mmap.mmap(-1, BLOCK, tagname=TELEMETRY_NAME, access=mmap.ACCESS_READ)
    except OSError:
        return None
    try:
        b = mm[:BLOCK]
    finally:
        mm.close()
    revid = struct.unpack_from("<I", b, OFF_REVID)[0]
    return GameState(b[OFF_SDK_ACTIVE] != 0, revid, b[OFF_PAUSED] != 0,
                     struct.unpack_from("<f", b, OFF_TRUCK_F)[0] * 3.6)


def screens_ready():
    """(real, virtual) when the virtual screen is on, the real screen's size and right of it."""
    real, virt = sd.real_and_virtual()
    if real and virt and virt.attached and real.primary and \
            (virt.left, virt.top, virt.width, virt.height) == (real.right, real.top, real.width, real.height):
        return real, virt
    return None


def backup(path: Path) -> Path:
    """Copy path to path.bak once: the first backup is the user's own file, never overwritten."""
    bak = path.with_name(path.name + ".bak")
    if path.exists() and not bak.exists():
        shutil.copy2(path, bak)
    return bak


# ---------------------------------------------------------------- game files

def read_config(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r'\s*uset\s+(\S+)\s+"([^"]*)"', line)
        if m:
            values[m.group(1)] = m.group(2)
    return values


def write_config(path: Path, values: dict[str, str]) -> list[str]:
    """Set `uset name "value"` lines in config.cfg, adding missing ones. Returns what changed."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    todo, changed = dict(values), []
    for i, line in enumerate(lines):
        m = re.match(r'(\s*uset\s+)(\S+)(\s+)"([^"]*)"', line)
        if m and m.group(2) in todo:
            new = todo.pop(m.group(2))
            if m.group(4) != new:
                lines[i] = f'{m.group(1)}{m.group(2)}{m.group(3)}"{new}"'
                changed.append(f"{m.group(2)} {m.group(4)} -> {new}")
    for k, v in todo.items():
        lines.append(f'uset {k} "{v}"')
        changed.append(f"{k} -> {v}")
    if changed:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def config_values() -> dict[str, str]:
    """Game window over both screens: the real one and the virtual one of the same size."""
    real = sd.real_and_virtual()[0] if WINDOWS else None
    w, h = (real.width, real.height) if real else (1920, 1080)
    return {"r_multimon_mode": "4", "r_fullscreen": "0", "r_windowed_borderless": "1",
            "r_mode_width": str(2 * w), "r_mode_height": str(h)}


def parse_multimon(path: Path) -> list[dict]:
    """The views of a multimon_config.sii: name, normalized rectangle, heading, pitch, FOV."""
    views = []
    for block in re.findall(r"monitor_config\s*:\s*\S+\s*\{(.*?)\}", path.read_text(), re.S):
        kv = dict(re.findall(r"^\s*(\w+)\s*:\s*(\S+)", block, re.M))
        views.append({"name": kv["name"], "rect": [float(kv[f"normalized_{k}"]) for k in ("x", "y", "width", "height")],
                      "heading": float(kv.get("heading_offset", 0)), "pitch": float(kv.get("pitch_offset", 0)),
                      "fov": float(kv.get("horizontal_fov_override", 0))})
    return views


def build_layout(real, old: dict) -> dict:
    """layout.json for the current screens: the game window covers the real screen and the virtual
    one right of it, and each view is where multimon_config.sii puts it in that window. Only that
    window is captured: the PC's other screens cost no capture time and do not shift the views."""
    gw, gh = 2 * real.width, real.height
    views, fovs, angles = {}, {}, {}
    for v in parse_multimon(MULTIMON):
        x, y, w, h = v["rect"]
        views[v["name"]] = [round(x * gw), round(y * gh), round(w * gw), round(h * gh)]
        if v["name"] != "main":
            fovs[v["name"]] = round(v["fov"]) if v["fov"] else 90
            angles[v["name"]] = [round(v["heading"]), round(v["pitch"])]
    capture = {"left": real.left, "top": real.top, "width": gw, "height": gh}
    return {"capture": capture, "hfov_deg": old.get("hfov_deg", 71.0),
            "game_window": [real.left, real.top, gw, gh], "view_fov_deg": fovs, "views": views,
            "view_angles": angles}


def read_layout() -> dict:
    try:
        return json.loads(LAYOUT.read_text())
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- fixes

def refuse_if_game_running(what: str):
    if game_running():
        raise FixError(f"close the game first: it rewrites {what} when it quits")


def fix_plugin() -> str:
    game = find_ets2()
    if game is None:
        raise FixError("ETS2 not found")
    with urllib.request.urlopen(PLUGIN_URL, timeout=60) as r:
        data = zipfile.ZipFile(io.BytesIO(r.read())).read(PLUGIN_MEMBER)
    if hashlib.sha256(data).hexdigest() != PLUGIN_SHA256:
        raise FixError("the downloaded plugin does not match the expected file")
    dest = game / PLUGIN
    if dest.exists() and dest.read_bytes() == data:
        return "scs-telemetry.dll already installed"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    except PermissionError:  # game folder not writable: copy as administrator
        tmp = Path(tempfile.gettempdir()) / "scs-telemetry.dll"
        tmp.write_bytes(data)
        sd.run_elevated("powershell.exe", f'-NoProfile -Command "New-Item -ItemType Directory -Force '
                        f"'{dest.parent}' | Out-Null; Copy-Item -Force '{tmp}' '{dest}'\"", show=0)
        if not dest.exists():
            raise FixError(f"could not copy the plugin to {dest.parent}")
    return f"installed scs-telemetry.dll (revision {EXPECTED_REVID}) in {dest.parent}"


def missing_packages() -> list[str]:
    needed = {"mss": "mss", "cv2": "opencv-python", "numpy": "numpy"}
    if sys.version_info < (3, 14):
        needed["zstandard"] = "zstandard"
    return [pkg for mod, pkg in needed.items() if importlib.util.find_spec(mod) is None]


def fix_packages() -> str:
    missing = missing_packages()
    if not missing:
        return "packages already installed"
    python = Path(sys.executable)
    if python.stem.lower() == "pythonw":  # pip needs the console interpreter
        python = python.with_name("python" + python.suffix)
    r = subprocess.run([str(python), "-m", "pip", "install", *missing], capture_output=True, text=True,
                       errors="replace", creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise FixError("pip failed: " + (r.stderr.strip().splitlines() or ["?"])[-1])
    importlib.invalidate_caches()
    return "installed " + ", ".join(missing)


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg") or shutil.which("ffmpeg", path=str(FFMPEG_LINKS))


def fix_ffmpeg() -> str:
    if find_ffmpeg() is None:
        r = subprocess.run(["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--accept-package-agreements",
                            "--accept-source-agreements", "--disable-interactivity"],
                           capture_output=True, text=True, errors="replace", creationflags=NO_WINDOW)
        if find_ffmpeg() is None:
            raise FixError(f"winget failed (code {r.returncode}): run `winget install Gyan.FFmpeg` yourself")
    # winget adds its Links folder to the user PATH, but this process still has the old one
    os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(Path(find_ffmpeg()).parent)
    return f"ffmpeg at {find_ffmpeg()}"


def fix_monitor() -> str:
    msgs = []
    if not sd.vdd_present():
        msgs.append(sd.install_vdd())
    msgs.append(sd.place_virtual())
    return "; ".join(msgs)


def fix_config() -> str:
    path = ets2_profile_dir() / "config.cfg"
    if not path.exists():
        raise FixError("config.cfg not found: start the game once")
    refuse_if_game_running("config.cfg")
    backup(path)
    changed = write_config(path, config_values())
    return "config.cfg: " + ", ".join(changed) if changed else "config.cfg already set"


def fix_multimon() -> str:
    dest = ets2_profile_dir() / "multimon_config.sii"
    if dest.exists() and dest.read_bytes() == MULTIMON.read_bytes():
        return "multimon_config.sii already in place"
    backup(dest)
    shutil.copyfile(MULTIMON, dest)
    return "copied multimon_config.sii" + (" (restart the game: it reads this file at startup)" if game_running() else "")


def fix_layout() -> str:
    ready = screens_ready()
    if ready is None:
        raise FixError("set up the virtual monitor first")
    old = read_layout()
    new = build_layout(ready[0], old)
    if old and all(old.get(k) == new[k] for k in new):
        return "layout.json already matches the screens"
    LAYOUT.write_text(json.dumps(new, indent=2) + "\n")
    return f"wrote {LAYOUT.name} for a {new['game_window'][2]}x{new['game_window'][3]} game window"


def undo() -> str:
    """Back to normal play: the game settings of the backups, multimon mode off, virtual screen off."""
    msgs = []
    path = ets2_profile_dir() / "config.cfg"
    if path.exists():
        refuse_if_game_running("config.cfg")
        bak = path.with_name(path.name + ".bak")
        old = read_config(bak) if bak.exists() else {}
        real = sd.real_and_virtual()[0]
        if old.get("r_multimon_mode") == "0" and real and int(old.get("r_mode_width", 0)) <= real.width:
            values = {k: old[k] for k in config_values() if k in old}  # backup of normal play: restore it
        else:  # no backup, or taken with the game window over both screens: window on the real screen
            values = {"r_mode_width": str(real.width), "r_mode_height": str(real.height)} if real else {}
        values["r_multimon_mode"] = "0"
        changed = write_config(path, values)
        msgs.append("config.cfg: " + (", ".join(changed) if changed else "unchanged"))
    sii = ets2_profile_dir() / "multimon_config.sii"
    bak = sii.with_name(sii.name + ".bak")
    if bak.exists():
        shutil.copyfile(bak, sii)
        msgs.append("multimon_config.sii restored")
    msgs.append(sd.turn_off_virtual())
    return "; ".join(msgs)


# ---------------------------------------------------------------- checks

def check_ets2() -> Check:
    title = "ETS2 install"
    if not WINDOWS:
        return Check("ets2", title, "unknown", "Windows only")
    game = find_ets2()
    if game is None:
        return Check("ets2", title, "missing", "Euro Truck Simulator 2 not found in the Steam libraries: install it")
    prof = ets2_profile_dir()
    if not prof.is_dir():
        return Check("ets2", title, "missing", f"{prof} not found: start the game once")
    return Check("ets2", title, "ok", str(game))


def check_plugin() -> Check:
    title = "Telemetry plugin"
    game = find_ets2()
    if game is None:
        return Check("plugin", title, "unknown", "ETS2 not found")
    if not (game / PLUGIN).exists():
        return Check("plugin", title, "missing", f"scs-telemetry.dll not in {(game / PLUGIN).parent}",
                     fix_plugin, "Install")
    state = read_telemetry()
    if state is None or not state.telemetry:
        return Check("plugin", title, "ok", "installed (revision checked once a game is loaded)")
    if state.revid != EXPECTED_REVID:
        return Check("plugin", title, "wrong", f"revision {state.revid}, need {EXPECTED_REVID} (restart the game "
                     "after the update)", fix_plugin, "Update")
    return Check("plugin", title, "ok", f"installed, revision {EXPECTED_REVID}")


def check_packages() -> Check:
    title = "Python packages"
    missing = missing_packages()
    if missing:
        return Check("packages", title, "missing", "missing: " + " ".join(missing), fix_packages, "Install")
    return Check("packages", title, "ok", "mss, opencv-python, numpy" + (", zstandard" if sys.version_info < (3, 14) else ""))


def check_ffmpeg() -> Check:
    title = "ffmpeg"
    path = find_ffmpeg()
    if path is None:  # optional: record.py falls back to OpenCV mp4v
        return Check("ffmpeg", title, "wrong", "not found: videos will be mp4v instead of H.264",
                     fix_ffmpeg, "Install")
    return Check("ffmpeg", title, "ok", path)


def check_monitor() -> Check:
    title = "Virtual monitor"
    if not WINDOWS:
        return Check("monitor", title, "unknown", "Windows only")
    real, virt = sd.real_and_virtual()
    if real is None:
        return Check("monitor", title, "unknown", "no screen found (no desktop session?)")
    size = f"{real.width}x{real.height}"
    if abs(real.width / real.height - 16 / 9) > 0.01:
        return Check("monitor", title, "wrong", f"the real screen is {size}: only 16:9 screens are supported")
    if virt is None or (not virt.attached and not sd.vdd_present()):  # outputs can outlive the device
        return Check("monitor", title, "missing", "Virtual Display Driver not installed",
                     fix_monitor, "Install (admin)")
    if (real.width, real.height) not in virt.modes:
        return Check("monitor", title, "wrong", f"the virtual screen has no {size} mode")
    if not virt.attached:
        return Check("monitor", title, "missing", "virtual screen is off", fix_monitor, "Turn on")
    if screens_ready() is None:
        where = f"{virt.width}x{virt.height} at ({virt.left}, {virt.top})"
        primary = "" if real.primary else ", and it is the primary screen"
        return Check("monitor", title, "wrong", f"virtual screen is {where}{primary}: must be {size} right of "
                     "the real screen", fix_monitor, "Place")
    return Check("monitor", title, "ok", f"{size} right of the real screen")


def check_config() -> Check:
    title = "Game settings (config.cfg)"
    if not WINDOWS:
        return Check("config", title, "unknown", "Windows only")
    path = ets2_profile_dir() / "config.cfg"
    if not path.exists():
        return Check("config", title, "missing", f"{path} not found: start the game once")
    values, want = read_config(path), config_values()
    bad = [f"{k} {values.get(k, '?')} (need {v})" for k, v in want.items() if values.get(k) != v]
    if bad:
        return Check("config", title, "wrong", ", ".join(bad), fix_config)
    return Check("config", title, "ok", f"multimon mode 4, borderless {want['r_mode_width']}x{want['r_mode_height']}")


def check_multimon() -> Check:
    title = "Views (multimon_config.sii)"
    if not WINDOWS:
        return Check("multimon", title, "unknown", "Windows only")
    path = ets2_profile_dir() / "multimon_config.sii"
    if not path.exists():
        return Check("multimon", title, "missing", f"not in {path.parent}", fix_multimon, "Copy")
    norm = lambda p: p.read_bytes().replace(b"\r\n", b"\n").strip()  # noqa: E731
    if norm(path) != norm(MULTIMON):
        return Check("multimon", title, "wrong", "differs from the repository's multimon_config.sii", fix_multimon, "Copy")
    return Check("multimon", title, "ok", "same as the repository")


def check_layout() -> Check:
    title = "Capture layout (layout.json)"
    if not WINDOWS:
        return Check("layout", title, "unknown", "Windows only")
    ready = screens_ready()
    if ready is None:
        return Check("layout", title, "unknown", "needs the virtual monitor first")
    old = read_layout()
    if not old:
        return Check("layout", title, "missing", f"{LAYOUT.name} missing or unreadable", fix_layout, "Write")
    new = build_layout(ready[0], old)
    diff = [k for k in new if old.get(k) != new[k]]
    if diff:
        return Check("layout", title, "wrong", "does not match the screens: " + ", ".join(diff), fix_layout, "Update")
    return Check("layout", title, "ok", f"{len(new['views']) - 1} extra views on the virtual screen")


CHECKS = [check_ets2, check_plugin, check_packages, check_ffmpeg, check_monitor,
          check_config, check_multimon, check_layout]


def run_checks() -> list[Check]:
    out = []
    for fn in CHECKS:
        try:
            out.append(fn())
        except Exception as e:  # a broken check must not hide the others
            out.append(Check(fn.__name__.removeprefix("check_"), fn.__name__, "unknown", f"check failed: {e}"))
    return out


def needs_fix(c: Check) -> bool:
    return c.fix is not None and c.status in ("missing", "wrong")


def fix_all(log: Callable[[str], None] = print) -> bool:
    """Fix the steps in order, re-checking after each one (the layout depends on the screens).
    Stops at the first failure. True when nothing is left to fix."""
    done = set()
    while True:
        todo = [c for c in run_checks() if needs_fix(c) and c.key not in done]
        if not todo:
            return not any(needs_fix(c) for c in run_checks())
        c = todo[0]
        done.add(c.key)
        try:
            log(f"{c.title}: {c.fix()}")
        except Exception as e:
            log(f"{c.title}: FAILED, {e}")
            return False


def auto_fix(tried: set) -> list[str]:
    """Put back what depends on the screens, for the open setup window: the virtual screen's size and
    place, layout.json and the game window. Returns what it changed (empty: nothing to do).

    It never turns the virtual screen on (off is the user's choice, "Turn off" / "Back to normal
    play"), installs nothing and leaves the game files alone. `tried` keeps the screen setups whose
    placement was already attempted, so a placement Windows refuses is not retried every tick."""
    done = []
    if not WINDOWS:
        return done
    real, virt = sd.real_and_virtual()
    if real is None or virt is None or not virt.attached:
        return done
    if screens_ready() is None:
        key = tuple((d.name, d.left, d.top, d.width, d.height, d.primary) for d in sd.displays() if d.attached)
        if key in tried:
            return done
        tried.add(key)
        if abs(real.width / real.height - 16 / 9) > 0.01 or (real.width, real.height) not in virt.modes:
            return done  # the checks say why; nothing automatic can fix it
        try:
            done.append(sd.place_virtual())
        except sd.DisplayError as e:
            return [f"could not place the virtual screen: {e}"]
        if screens_ready() is None:
            return done
    ready = screens_ready()
    old = read_layout()
    if old != {**old, **build_layout(ready[0], old)}:
        done.append(fix_layout())
    want, win = read_layout().get("game_window"), game_window_rect()
    if want and win and list(win) != want and place_game_window(want):
        done.append(f"game window moved to {want[2]}x{want[3]} at ({want[0]}, {want[1]})")
    return done


def print_checks() -> int:
    marks = {"ok": "[ ok ]", "missing": "[miss]", "wrong": "[FAIL]", "unknown": "[ ?? ]"}
    checks = run_checks()
    for c in checks:
        print(f"{marks[c.status]} {c.key:9} {c.title:30} {c.message}" + (f"  -> fix: {c.fix_label}" if needs_fix(c) else ""))
    state = read_telemetry()
    win = game_window_rect()
    print(f"\ngame: {'running' if win else 'not running'}"
          + (f", window {win}" if win else "")
          + (f", telemetry {'on' if state.telemetry else 'off'}" if state else ""))
    return 0 if all(c.status == "ok" for c in checks) else 1


# ---------------------------------------------------------------- window

def run_ui():
    import queue
    import threading
    import tkinter as tk
    from tkinter import messagebox, ttk

    colors = {"ok": "#1a7f37", "missing": "#cf222e", "wrong": "#bc4c00", "unknown": "#6e7781"}
    icons = {"ok": "✔", "missing": "✖", "wrong": "!", "unknown": "?"}

    root = tk.Tk()
    root.title("ETS2 recording setup")
    root.minsize(820, 0)
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    pad = {"padx": 10, "pady": 4}
    busy = {"on": False}
    results: queue.Queue = queue.Queue()
    auto_results: queue.Queue = queue.Queue()
    lock = threading.Lock()  # one fix at a time: a button's or the automatic one's
    actions: list[ttk.Button] = []  # disabled while a fix runs

    bar = ttk.Frame(root)  # buttons at the bottom, packed last
    summary = ttk.Label(bar)

    # --- recording: record.Recorder in a background thread, F9/F10/F11 still work in game
    recbox = ttk.LabelFrame(root, text="Recording")
    recbox.pack(fill="x", **pad)
    recbox.columnconfigure(0, weight=1)
    rec = {"r": None, "t": None, "starting": False}
    rec_events: queue.Queue = queue.Queue()
    rec_state = tk.Label(recbox, text="Not recording", font=("Segoe UI", 16, "bold"), fg=colors["unknown"])
    rec_state.grid(row=0, column=0, sticky="w", padx=10, pady=(6, 0))
    rec_info = ttk.Label(recbox, text="")
    rec_info.grid(row=1, column=0, columnspan=3, sticky="w", padx=10)
    ttk.Label(recbox, wraplength=780, text="Drive in the interior camera (key 1), with a gamepad or a wheel: "
              "keyboard steering pauses the recording. In game, F9 starts and stops the recording: press it "
              "BEFORE switching to another camera. F10 ends the recorder. After a crash, F11 throws away the "
              "last minute and stops the recording.").grid(
        row=2, column=0, columnspan=3, sticky="w", padx=10, pady=(4, 0))
    lane_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(recbox, variable=lane_var, text="Lane assist is ON (saved with the sessions; keep it off)").grid(
        row=3, column=0, sticky="w", padx=8, pady=2)
    rec_log = tk.Listbox(recbox, height=4, activestyle="none")
    rec_log.grid(row=4, column=0, columnspan=3, sticky="ew", padx=10, pady=(2, 8))

    def rec_running() -> bool:
        return rec["starting"] or (rec["t"] is not None and rec["t"].is_alive())

    def rec_worker():
        try:
            import record
            r = record.Recorder(LAYOUT if LAYOUT.exists() else None, REC_DIR, lane_var.get(), log=rec_events.put)
            rec["r"] = r
            r.start()
            rec["starting"] = False
            r.run()
        except (Exception, SystemExit) as e:
            rec_events.put(f"recorder stopped: {e}")
        finally:
            rec["starting"] = False

    def rec_clicked():
        r = rec["r"]
        if rec["t"] is not None and rec["t"].is_alive() and r is not None:
            r.toggle()
        elif not rec["starting"]:
            rec["starting"], rec["r"] = True, None
            rec["t"] = threading.Thread(target=rec_worker, daemon=True)
            rec["t"].start()

    def open_recordings():
        REC_DIR.mkdir(exist_ok=True)
        os.startfile(REC_DIR)

    rec_btn = ttk.Button(recbox, text="Start recording", width=18, command=rec_clicked)
    rec_btn.grid(row=0, column=2, sticky="e", padx=10, pady=(6, 0))
    ttk.Button(recbox, text="Open recordings folder", command=open_recordings).grid(
        row=0, column=1, sticky="e", pady=(6, 0))
    lane_var.trace_add("write", lambda *_: rec["r"] and rec["r"].set_lane_assist(lane_var.get()))

    def rec_tick():
        while True:
            try:
                msg = rec_events.get_nowait()
            except queue.Empty:
                break
            rec_log.insert(0, f"{time.strftime('%H:%M:%S')}  {msg}")
            rec_log.delete(50, "end")
        r = rec["r"]
        if rec["starting"]:
            rec_state.config(text="Starting...", fg=colors["unknown"])
            rec_btn.config(state="disabled")
        elif r is not None and rec_running():
            st = r.status()
            if st["state"] == "REC":
                rec_state.config(text=f"● Recording  {st['session_s']:.0f} s", fg=colors["missing"])
            elif st["recording"]:
                if st["game"] != "driving":
                    why = f"game {st['game']}"
                elif st["input"] == "keyboard":
                    why = "keyboard steering, use the gamepad or wheel"
                else:
                    why = "move the gamepad stick or the wheel"
                rec_state.config(text=f"Waiting: {why}", fg=colors["wrong"])
            else:
                rec_state.config(text="Not recording (F9 or the button to start)", fg=colors["unknown"])
            speed = "" if st["speed_kmh"] != st["speed_kmh"] else f", {st['speed_kmh']:.0f} km/h"
            if st.get("blinker"):
                speed += f", blinker {st['blinker']}"
            if st.get("wipers"):
                speed += ", wipers on"
            rec_info.config(text=f"Game: {st['game']}{speed}   |   steering: {st['input']}   |   "
                                 f"kept {st['saved']} session(s), "
                                 f"{st['saved_s'] / 60:.1f} min   |   dropped {st['dropped']}   |   "
                                 f"{st['shard']} {st['shard_mb']:.0f} MB")
            rec_btn.config(text="Stop recording" if st["recording"] else "Start recording", state="normal")
        else:
            rec_state.config(text="Not recording", fg=colors["unknown"])
            rec_btn.config(text="Start recording", state="normal")
        root.after(200, rec_tick)

    def on_close():
        if not rec_running() or rec["r"] is None:
            root.destroy()
            return
        rec["r"].quit()  # finishes and saves the current session
        rec_state.config(text="Saving the last session...", fg=colors["wrong"])

        def wait():
            if rec_running():
                root.after(200, wait)
            else:
                root.destroy()
        wait()

    root.protocol("WM_DELETE_WINDOW", on_close)

    # --- setup steps
    steps = ttk.LabelFrame(root, text="Setup")
    steps.pack(fill="x", **pad)
    steps.columnconfigure(2, weight=1)
    rows: dict[str, tuple] = {}
    log = ttk.Label(root, wraplength=780, justify="left")

    def run_task(label: str, fn: Callable[[], str]):
        """Run a fix in the background: downloads, pip and UAC prompts must not freeze the window."""
        if busy["on"]:
            return
        busy["on"] = True
        for b in actions:
            b.config(state="disabled")
        log.config(text=f"{label}...", foreground="")

        def work():
            try:
                with lock:
                    results.put(("ok", fn()))
            except Exception as e:
                results.put(("err", f"{label}: {e}"))

        threading.Thread(target=work, daemon=True).start()
        root.after(100, poll)

    def poll():
        try:
            kind, msg = results.get_nowait()
        except queue.Empty:
            root.after(100, poll)
            return
        busy["on"] = False
        log.config(text=msg, foreground=colors["missing"] if kind == "err" else colors["ok"])
        refresh_checks()

    def refresh_checks():
        checks = run_checks()
        for i, c in enumerate(checks):
            if c.key not in rows:
                icon = tk.Label(steps, font=("Segoe UI", 12, "bold"), width=2)
                name = ttk.Label(steps, font=("Segoe UI", 10, "bold"))
                msg = ttk.Label(steps, wraplength=440)
                btn = ttk.Button(steps, width=14)
                icon.grid(row=i, column=0, padx=(8, 2), pady=3)
                name.grid(row=i, column=1, sticky="w", padx=4)
                msg.grid(row=i, column=2, sticky="w", padx=4)
                btn.grid(row=i, column=3, sticky="e", padx=8)
                actions.append(btn)
                rows[c.key] = (icon, name, msg, btn)
            icon, name, msg, btn = rows[c.key]
            icon.config(text=icons[c.status], fg=colors[c.status])
            name.config(text=c.title)
            msg.config(text=c.message)
            if needs_fix(c):
                btn.config(text=c.fix_label, command=lambda c=c: run_task(c.title, c.fix),
                           state="disabled" if busy["on"] else "normal")
                btn.grid()
            else:
                btn.grid_remove()
        todo = [c for c in checks if c.status in ("missing", "wrong")]
        fixable = [c for c in todo if needs_fix(c)]
        summary.config(text="Everything is ready." if not todo else
                       f"{len(todo)} step(s) to fix" + ("" if len(fixable) == len(todo) else
                                                        f", {len(todo) - len(fixable)} by hand (see docs/recording.md)"),
                       foreground=colors["ok" if not todo else "wrong"])
        fix_all_btn.config(state="normal" if fixable and not busy["on"] else "disabled")
        for b in (check_btn, recheck_btn, on_btn, off_btn, remove_btn, undo_btn):
            b.config(state="disabled" if busy["on"] else "normal")

    log.pack(fill="x", padx=12)

    # --- live game state
    game = ttk.LabelFrame(root, text="Game")
    game.pack(fill="x", **pad)
    live = {k: ttk.Label(game) for k in ("telemetry", "state", "window")}
    for i, (k, text) in enumerate([("telemetry", "Telemetry"), ("state", "State"), ("window", "Window")]):
        ttk.Label(game, text=text, font=("Segoe UI", 10, "bold")).grid(row=i, column=0, sticky="w", padx=(10, 6), pady=2)
        live[k].grid(row=i, column=1, sticky="w")

    def set_live(key, text, status):
        live[key].config(text=text, foreground=colors[status])

    def refresh_live():
        state, win = read_telemetry(), game_window_rect()
        if win is None:
            set_live("telemetry", "game not running", "unknown")
            set_live("state", "-", "unknown")
            set_live("window", "-", "unknown")
        else:
            if state is None or not state.telemetry:
                set_live("telemetry", "no data: load a game (is scs-telemetry.dll installed?)", "missing")
            elif state.revid != EXPECTED_REVID:
                set_live("telemetry", f"plugin revision {state.revid}, need {EXPECTED_REVID}", "wrong")
            else:
                set_live("telemetry", "connected", "ok")
            if state and state.telemetry:
                set_live("state", "paused" if state.paused else f"driving, {state.speed_kmh:.0f} km/h",
                         "wrong" if state.paused else "ok")
            else:
                set_live("state", "-", "unknown")
            want = read_layout().get("game_window")
            if want and list(win) != want:
                who = "moving it" if auto_var.get() else "record.py moves it"
                set_live("window", f"{win[2]}x{win[3]} at ({win[0]}, {win[1]}): {who} to "
                                   f"{want[2]}x{want[3]} at ({want[0]}, {want[1]})", "wrong")
            else:
                set_live("window", f"{win[2]}x{win[3]} at ({win[0]}, {win[1]})", "ok")
        root.after(1000, refresh_live)

    # --- keep the screens, layout.json and the game window in place while this window is open
    auto_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(game, variable=auto_var, text="Keep the virtual screen, layout.json and the game window in "
                    "place automatically").grid(row=3, column=0, columnspan=2, sticky="w", padx=8, pady=(2, 4))
    tried: set = set()
    auto_thread = {"t": None}

    def auto_tick():
        t = auto_thread["t"]
        # not while recording: the recorder keeps the window in place, and moving screens would break it
        if auto_var.get() and not busy["on"] and not rec_running() and (t is None or not t.is_alive()):
            def work():
                if not lock.acquire(blocking=False):
                    return
                try:
                    msgs = auto_fix(tried)
                except Exception as e:
                    msgs = [f"failed, {e}"]
                finally:
                    lock.release()
                if msgs:
                    auto_results.put(msgs)

            auto_thread["t"] = threading.Thread(target=work, daemon=True)
            auto_thread["t"].start()
        try:
            msgs = auto_results.get_nowait()
        except queue.Empty:
            pass
        else:
            log.config(text="Automatic: " + "; ".join(msgs), foreground=colors["ok"])
            if not busy["on"]:
                refresh_checks()
        root.after(2000, auto_tick)

    # --- virtual screen and normal play
    tools = ttk.LabelFrame(root, text="Virtual screen")
    tools.pack(fill="x", **pad)
    ttk.Label(tools, text="Turn it off when you do not record, and back on before recording.").pack(
        side="left", padx=10, pady=4)

    def uninstall_clicked():
        if messagebox.askyesno("Remove the virtual screen", "Uninstall Virtual Display Driver?\n\nWindows asks "
                               "for administrator rights. \"Install (admin)\" puts it back.", parent=root):
            run_task("Removing the virtual screen", sd.uninstall_vdd)

    def undo_clicked():
        if messagebox.askyesno("Back to normal play", "Restore your game settings (multimon off) and turn the "
                               "virtual screen off?\n\nThe game must be closed.", parent=root):
            run_task("Back to normal play", undo)

    undo_btn = ttk.Button(tools, text="Back to normal play", command=undo_clicked)
    undo_btn.pack(side="right", padx=(4, 10), pady=4)
    remove_btn = ttk.Button(tools, text="Uninstall", command=uninstall_clicked)
    remove_btn.pack(side="right", padx=4)
    off_btn = ttk.Button(tools, text="Turn off", command=lambda: run_task("Turning the virtual screen off", sd.turn_off_virtual))
    off_btn.pack(side="right", padx=4)
    on_btn = ttk.Button(tools, text="Turn on", command=lambda: run_task("Turning the virtual screen on", fix_monitor))
    on_btn.pack(side="right", padx=4)

    # --- check layout
    shots = ttk.LabelFrame(root, text="Capture check")
    shots.pack(fill="both", expand=True, **pad)
    shot_msg = ttk.Label(shots, text="Start the game in the interior camera (key 1), then click "
                                     "\"Check layout\": the red boxes must frame the views.", wraplength=780)
    shot_msg.pack(anchor="w", padx=10, pady=4)
    full_img = ttk.Label(shots)
    full_img.pack(padx=10)
    thumbs = ttk.Frame(shots)
    thumbs.pack(padx=10, pady=(4, 8))
    images = []  # keep references, or tkinter frees them

    def to_photo(img, width):
        import base64

        import cv2
        h, w = img.shape[:2]
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        photo = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", img)[1].tobytes()))
        images.append(photo)
        return photo

    def grab():
        try:
            import record
            layout = record.load_layout(LAYOUT)
            screen = record.Screen(layout)
            record.GameWindow(layout.get("game_window")).ensure()
            full, views = record.grab_check(screen)
        except (Exception, SystemExit) as e:
            shot_msg.config(text=f"Capture failed: {e}", foreground=colors["missing"])
            return
        finally:
            root.deiconify()
            check_btn.config(state="normal")
        images.clear()
        full_img.config(image=to_photo(full, 760))
        for w in thumbs.winfo_children():
            w.destroy()
        for i, name in enumerate(n for n in views if n != "main"):
            ttk.Label(thumbs, image=to_photo(views[name], 250)).grid(row=0, column=i, padx=2)
            ttk.Label(thumbs, text=name).grid(row=1, column=i)
        shot_msg.config(text="Saved check_layout.jpg and check_<view>.jpg. The views below must show the "
                             "road ahead, the left and the right of the truck.", foreground="")

    def check_layout_clicked():
        check_btn.config(state="disabled")
        shot_msg.config(text="Capturing in 3 s...", foreground="")
        root.iconify()  # get out of the way of the main view
        root.after(3000, grab)

    # --- buttons
    bar.pack(fill="x", **pad)
    summary.pack(side="left")
    check_btn = ttk.Button(bar, text="Check layout", command=check_layout_clicked)
    check_btn.pack(side="right")
    recheck_btn = ttk.Button(bar, text="Re-check", command=refresh_checks)
    recheck_btn.pack(side="right", padx=6)

    def fix_all_clicked():
        lines = []
        run_task("Fixing every step", lambda: (fix_all(lines.append), "\n".join(lines))[1])

    fix_all_btn = ttk.Button(bar, text="Fix all", command=fix_all_clicked)
    fix_all_btn.pack(side="right")

    # re-check when the window comes back to the front (game started, screen plugged, ...)
    def on_focus(event):
        if event.widget is root and not busy["on"]:
            refresh_checks()

    root.bind("<FocusIn>", on_focus)
    refresh_checks()
    refresh_live()
    auto_tick()
    rec_tick()
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print the status of every setup step and exit")
    ap.add_argument("--fix", nargs="+", metavar="STEP", help="fix these steps (keys shown by --check), or 'all'")
    ap.add_argument("--undo", action="store_true", help="restore normal play and turn the virtual screen off")
    ap.add_argument("--remove-virtual", action="store_true", help="uninstall Virtual Display Driver (admin)")
    args = ap.parse_args()
    if not WINDOWS and not args.check:
        sys.exit("only --check works outside Windows")
    if args.remove_virtual:
        print(sd.uninstall_vdd())
    elif args.undo:
        print(undo())
    elif args.fix:
        if args.fix == ["all"]:
            sys.exit(0 if fix_all() else 1)
        for c in run_checks():
            if c.key in args.fix:
                print(f"{c.title}: {c.fix() if needs_fix(c) else 'nothing to fix'}")
    elif args.check:
        sys.exit(print_checks())
    else:
        run_ui()


if __name__ == "__main__":
    main()
