"""Setup assistant for record.py: checks every step of docs/recording.md and shows it in a window.

    python setup.py            open the setup window (Windows)
    python setup.py --check    print the status of every setup step and exit

Each step is "ok", "missing", "wrong" or "unknown" (cannot be checked yet, e.g. the game is not
running), with a short message. The window re-checks when it gets the focus, shows the game's live
state (telemetry, pause, window position) and can capture one frame with the views outlined, like
`record.py --check`.

Only the standard library is needed to run the checks and open the window: the packages that
record.py needs are among the things being checked.
"""

import argparse
import ctypes
import importlib.util
import json
import mmap
import re
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYOUT = HERE / "layout.json"
MULTIMON = HERE / "multimon_config.sii"

ETS2_APPID = "227300"
ETS2_DIR = "Euro Truck Simulator 2"
PLUGIN = Path("bin", "win_x64", "plugins", "scs-telemetry.dll")
CONFIG_VALUES = {"r_multimon_mode": "4", "r_fullscreen": "0", "r_windowed_borderless": "1",
                 "r_mode_width": "3840", "r_mode_height": "1080"}
SCREEN = (1920, 1080)  # size of the real and of the virtual screen
# Display adapter names of the virtual monitor driver (Windows display settings > Advanced display).
# Other virtual adapters (Parsec, ...) are on purpose not in the list: they are left alone.
VIRTUAL_ADAPTERS = ("Virtual Display Driver", "IddSampleDriver")

# SCS telemetry shared memory (same offsets as record.py)
TELEMETRY_NAME = "Local\\SCSTelemetry"
BLOCK = 32 * 1024
OFF_SDK_ACTIVE, OFF_PAUSED, OFF_REVID, OFF_TRUCK_F = 0, 4, 40, 948
EXPECTED_REVID = 12

WINDOWS = sys.platform == "win32"


@dataclass
class Check:
    key: str
    title: str
    status: str  # ok / missing / wrong / unknown
    message: str


# ---------------------------------------------------------------- Windows helpers

if WINDOWS:
    import ctypes.wintypes as wt
    import winreg

    try:  # physical pixels, as mss and the game see them
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD),
                    ("szDevice", wt.WCHAR * 32)]

    class DISPLAY_DEVICEW(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("DeviceName", wt.WCHAR * 32), ("DeviceString", wt.WCHAR * 128),
                    ("StateFlags", wt.DWORD), ("DeviceID", wt.WCHAR * 128), ("DeviceKey", wt.WCHAR * 128)]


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


@dataclass
class Monitor:
    left: int
    top: int
    width: int
    height: int
    primary: bool
    adapter: str = ""  # display adapter name, e.g. "NVIDIA GeForce ..." or "Virtual Display Driver"

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def virtual(self) -> bool:
        return any(name.lower() in self.adapter.lower() for name in VIRTUAL_ADAPTERS)

    def describe(self) -> str:
        return f"{self.adapter or 'screen'} {self.width}x{self.height} at ({self.left}, {self.top})"


def adapter_names() -> dict[str, str]:
    """Display device name (\\\\.\\DISPLAY3) -> adapter name."""
    out, i = {}, 0
    while True:
        dev = DISPLAY_DEVICEW(cb=ctypes.sizeof(DISPLAY_DEVICEW))
        if not ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(dev), 0):
            return out
        out[dev.DeviceName] = dev.DeviceString
        i += 1


def monitors() -> list[Monitor]:
    if not WINDOWS:
        return []
    out = []
    adapters = adapter_names()

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)
    def enum(hmon, _hdc, _rect, _):
        info = MONITORINFOEXW(cbSize=ctypes.sizeof(MONITORINFOEXW))
        ctypes.windll.user32.GetMonitorInfoW(hmon, ctypes.byref(info))
        r = info.rcMonitor
        out.append(Monitor(r.left, r.top, r.right - r.left, r.bottom - r.top, bool(info.dwFlags & 1),
                           adapters.get(info.szDevice, "")))
        return True

    ctypes.windll.user32.EnumDisplayMonitors(None, None, enum, 0)
    return out


def find_screens(mons: list[Monitor]) -> tuple[Monitor | None, Monitor | None]:
    """(main screen, virtual screen). The main screen is the primary one. The virtual screen is
    found by its adapter name, wherever it is placed, so that a real second screen is never taken
    for it. Only if Windows gave no adapter names at all is the screen right of the main one used."""
    main = next((m for m in mons if m.primary), None)
    if main is None:
        return None, None
    virt = next((m for m in mons if m.virtual and m is not main), None)
    if virt is None and not any(m.adapter for m in mons):
        virt = next((m for m in mons if m is not main and m.left == main.right and m.top == main.top), None)
    return main, virt


def capture_rect(main: Monitor, virt: Monitor) -> dict[str, int]:
    """Desktop rectangle covered by the game window: the main screen and the virtual one."""
    return {"left": main.left, "top": main.top, "width": main.width + virt.width, "height": main.height}


def game_window_rect() -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the ETS2 window, or None if the game is not running."""
    if not WINDOWS:
        return None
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
    if not found:
        return None
    r = wt.RECT()
    user32.GetWindowRect(found[0], ctypes.byref(r))
    return r.left, r.top, r.right - r.left, r.bottom - r.top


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


# ---------------------------------------------------------------- checks

def check_ets2() -> Check:
    title = "ETS2 install"
    if not WINDOWS:
        return Check("ets2", title, "unknown", "Windows only")
    game = find_ets2()
    if game is None:
        return Check("ets2", title, "missing", "Euro Truck Simulator 2 not found in the Steam libraries")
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
        return Check("plugin", title, "missing", f"scs-telemetry.dll not in {(game / PLUGIN).parent}")
    state = read_telemetry()
    if state is None or not state.telemetry:
        return Check("plugin", title, "ok", "installed (revision checked once a game is loaded)")
    if state.revid != EXPECTED_REVID:
        return Check("plugin", title, "wrong", f"revision {state.revid}, need {EXPECTED_REVID}")
    return Check("plugin", title, "ok", f"installed, revision {EXPECTED_REVID}")


def check_packages() -> Check:
    title = "Python packages"
    needed = {"mss": "mss", "cv2": "opencv-python", "numpy": "numpy"}
    if sys.version_info < (3, 14):
        needed["zstandard"] = "zstandard"
    missing = [pkg for mod, pkg in needed.items() if importlib.util.find_spec(mod) is None]
    if missing:
        return Check("packages", title, "missing", "pip install " + " ".join(missing))
    return Check("packages", title, "ok", ", ".join(needed.values()))


def check_ffmpeg() -> Check:
    title = "ffmpeg"
    path = shutil.which("ffmpeg")
    if path is None:  # optional: record.py falls back to OpenCV mp4v
        return Check("ffmpeg", title, "wrong", "not found: videos will be mp4v instead of H.264")
    return Check("ffmpeg", title, "ok", path)


def check_monitor() -> Check:
    title = "Virtual monitor"
    if not WINDOWS:
        return Check("monitor", title, "unknown", "Windows only")
    mons = monitors()
    main, virt = find_screens(mons)
    if main is None:
        return Check("monitor", title, "unknown", "no screen found (no desktop session?)")
    if main.virtual:
        return Check("monitor", title, "wrong", "the virtual screen is the main display: in Windows display "
                     "settings, select your real screen and tick \"Make this my main display\"")
    if (main.width, main.height) != SCREEN:
        return Check("monitor", title, "wrong",
                     f"main screen is {main.width}x{main.height}, only 1920x1080 is supported")
    if virt is None:
        if len(mons) > 1:
            return Check("monitor", title, "missing", "no Virtual Display Driver screen among the "
                         f"{len(mons)} screens (install it, Extend mode)")
        return Check("monitor", title, "missing", "no second screen (Virtual Display Driver, Extend mode)")
    if (virt.width, virt.height) != SCREEN:
        return Check("monitor", title, "wrong", f"virtual screen is {virt.width}x{virt.height}, need 1920x1080")
    if (virt.left, virt.top) != (main.right, main.top):
        msg = (f"virtual screen is at ({virt.left}, {virt.top}): place it right of the main screen, "
               "top edges aligned")
        blocker = next((m for m in mons if m is not virt and m.left == main.right and m.top < main.top + main.height
                        and m.top + m.height > main.top), None)
        if blocker:
            msg += f", and move the {blocker.describe()} elsewhere (left or below)"
        return Check("monitor", title, "wrong", msg)
    others = len(mons) - 2
    return Check("monitor", title, "ok", "1920x1080 right of the main screen"
                 + (f" ({others} other screen(s), not captured)" if others else ""))


def read_config(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r'\s*uset\s+(\S+)\s+"([^"]*)"', line)
        if m:
            values[m.group(1)] = m.group(2)
    return values


def check_config() -> Check:
    title = "Game settings (config.cfg)"
    if not WINDOWS:
        return Check("config", title, "unknown", "Windows only")
    path = ets2_profile_dir() / "config.cfg"
    if not path.exists():
        return Check("config", title, "missing", f"{path} not found: start the game once")
    values = read_config(path)
    bad = [f"{k} {values.get(k, '?')} (need {v})" for k, v in CONFIG_VALUES.items() if values.get(k) != v]
    if bad:
        return Check("config", title, "wrong", ", ".join(bad))
    return Check("config", title, "ok", "multimon mode 4, borderless 3840x1080")


def check_multimon() -> Check:
    title = "Views (multimon_config.sii)"
    if not WINDOWS:
        return Check("multimon", title, "unknown", "Windows only")
    path = ets2_profile_dir() / "multimon_config.sii"
    if not path.exists():
        return Check("multimon", title, "missing", f"copy multimon_config.sii to {path.parent}")
    norm = lambda p: p.read_bytes().replace(b"\r\n", b"\n").strip()  # noqa: E731
    if norm(path) != norm(MULTIMON):
        return Check("multimon", title, "wrong", "differs from the repository's multimon_config.sii")
    return Check("multimon", title, "ok", "same as the repository")


def check_layout() -> Check:
    title = "Capture layout (layout.json)"
    if not LAYOUT.exists():
        return Check("layout", title, "missing", f"{LAYOUT.name} not found next to setup.py")
    try:
        layout = json.loads(LAYOUT.read_text())
        views = layout["views"]
    except (ValueError, KeyError) as e:
        return Check("layout", title, "wrong", f"unreadable: {e}")
    if not WINDOWS:
        return Check("layout", title, "unknown", "Windows only")
    mons = monitors()
    main, right = find_screens(mons)
    if main is None or right is None or check_monitor().status != "ok":
        return Check("layout", title, "unknown", "needs the virtual monitor first")
    # only the main + virtual screens are captured: the PC's other screens neither cost capture
    # time nor shift the views, which are relative to this rectangle
    want_capture = capture_rect(main, right)
    if layout.get("capture") != want_capture:
        return Check("layout", title, "wrong", f"capture must be {json.dumps(want_capture)} (main + virtual screen)")
    ox, oy = want_capture["left"], want_capture["top"]
    problems = []
    want_window = [main.left, main.top, main.width + right.width, main.height]
    if layout.get("game_window") != want_window:
        problems.append(f"game_window should be {want_window}")
    if views.get("main") != [main.left - ox, main.top - oy, main.width, main.height]:
        problems.append("main view is not the main screen")
    vx, vy = right.left - ox, right.top - oy
    for name, rect in views.items():
        if name == "main":
            continue
        x, y, w, h = rect
        if not (vx <= x and vy <= y and x + w <= vx + right.width and y + h <= vy + right.height):
            problems.append(f"{name} view is outside the virtual screen")
    if problems:
        return Check("layout", title, "wrong", "; ".join(problems))
    return Check("layout", title, "ok", f"{len(views) - 1} extra views on the virtual screen")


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


def print_checks():
    marks = {"ok": "[ ok ]", "missing": "[miss]", "wrong": "[FAIL]", "unknown": "[ ?? ]"}
    checks = run_checks()
    for c in checks:
        print(f"{marks[c.status]} {c.title:30} {c.message}")
    state = read_telemetry()
    win = game_window_rect()
    print(f"\ngame: {'running' if win else 'not running'}"
          + (f", window {win}" if win else "")
          + (f", telemetry {'on' if state.telemetry else 'off'}" if state else ""))
    return 0 if all(c.status == "ok" for c in checks) else 1


# ---------------------------------------------------------------- window

def run_ui():
    import tkinter as tk
    from tkinter import ttk

    colors = {"ok": "#1a7f37", "missing": "#cf222e", "wrong": "#bc4c00", "unknown": "#6e7781"}
    icons = {"ok": "✔", "missing": "✖", "wrong": "!", "unknown": "?"}

    root = tk.Tk()
    root.title("ETS2 recording setup")
    root.minsize(760, 0)
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    pad = {"padx": 10, "pady": 4}

    # --- setup steps
    steps = ttk.LabelFrame(root, text="Setup")
    steps.pack(fill="x", **pad)
    steps.columnconfigure(2, weight=1)
    rows: dict[str, tuple[tk.Label, ttk.Label, ttk.Label]] = {}
    bar = ttk.Frame(root)  # buttons at the bottom, packed last
    summary = ttk.Label(bar)

    def refresh_checks():
        checks = run_checks()
        for i, c in enumerate(checks):
            if c.key not in rows:
                icon = tk.Label(steps, font=("Segoe UI", 12, "bold"), width=2)
                name = ttk.Label(steps, font=("Segoe UI", 10, "bold"))
                msg = ttk.Label(steps, wraplength=480)
                icon.grid(row=i, column=0, padx=(8, 2), pady=3)
                name.grid(row=i, column=1, sticky="w", padx=4)
                msg.grid(row=i, column=2, sticky="w", padx=4)
                rows[c.key] = (icon, name, msg)
            icon, name, msg = rows[c.key]
            icon.config(text=icons[c.status], fg=colors[c.status])
            name.config(text=c.title)
            msg.config(text=c.message)
        todo = [c for c in checks if c.status in ("missing", "wrong")]
        summary.config(text="Everything is ready." if not todo else
                       f"{len(todo)} step(s) to fix. See docs/recording.md for now.",
                       foreground=colors["ok" if not todo else "wrong"])

    # --- live game state
    game = ttk.LabelFrame(root, text="Game")
    game.pack(fill="x", **pad)
    live = {k: ttk.Label(game) for k in ("telemetry", "state", "window")}
    for i, (k, text) in enumerate([("telemetry", "Telemetry"), ("state", "State"), ("window", "Window")]):
        ttk.Label(game, text=text, font=("Segoe UI", 10, "bold")).grid(row=i, column=0, sticky="w", padx=(10, 6), pady=2)
        live[k].grid(row=i, column=1, sticky="w")

    def layout_window() -> list | None:
        try:
            return json.loads(LAYOUT.read_text()).get("game_window")
        except (OSError, ValueError):
            return None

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
                set_live("telemetry", "no data: is scs-telemetry.dll installed?", "missing")
            elif state.revid != EXPECTED_REVID:
                set_live("telemetry", f"plugin revision {state.revid}, need {EXPECTED_REVID}", "wrong")
            else:
                set_live("telemetry", "connected", "ok")
            if state and state.telemetry:
                set_live("state", "paused" if state.paused else f"driving, {state.speed_kmh:.0f} km/h",
                         "wrong" if state.paused else "ok")
            else:
                set_live("state", "-", "unknown")
            want = layout_window()
            if want and list(win) != want:
                set_live("window", f"{win[2]}x{win[3]} at ({win[0]}, {win[1]}): record.py moves it to "
                                   f"{want[2]}x{want[3]} at ({want[0]}, {want[1]})", "wrong")
            else:
                set_live("window", f"{win[2]}x{win[3]} at ({win[0]}, {win[1]})", "ok")
        root.after(1000, refresh_live)

    # --- check layout
    shots = ttk.LabelFrame(root, text="Capture check")
    shots.pack(fill="both", expand=True, **pad)
    shot_msg = ttk.Label(shots, text="Start the game in the interior camera (key 1), then click "
                                     "\"Check layout\": the red boxes must frame the views.", wraplength=720)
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
        full_img.config(image=to_photo(full, 720))
        for w in thumbs.winfo_children():
            w.destroy()
        for i, name in enumerate(n for n in views if n != "main"):
            ttk.Label(thumbs, image=to_photo(views[name], 236)).grid(row=0, column=i, padx=2)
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
    ttk.Button(bar, text="Re-check", command=refresh_checks).pack(side="right", padx=6)

    # re-check when the window comes back to the front (game started, screen plugged, ...)
    def on_focus(event):
        if event.widget is root:
            refresh_checks()

    root.bind("<FocusIn>", on_focus)
    refresh_checks()
    refresh_live()
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print the status of every setup step and exit")
    args = ap.parse_args()
    if args.check:
        sys.exit(print_checks())
    if not WINDOWS:
        sys.exit("the setup window only works on Windows (use --check to see the checks)")
    run_ui()


if __name__ == "__main__":
    main()
