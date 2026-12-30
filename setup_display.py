"""Screens for setup.py: find the real screen and the virtual one, install the virtual display
driver, and place, turn on or turn off the virtual screen. Windows only, standard library only.

The virtual screen comes from Virtual Display Driver (https://github.com/VirtualDrivers/
Virtual-Display-Driver, device Root\\MttVDD). For recording it must have the same size as the real
screen, sit right of it, and the real screen must stay the primary one (the game opens there).
The game window is one rectangle over both, so nothing may sit between them: on a PC with several
screens, the ones right of the primary screen move further right while the virtual screen is on,
and come back when it is turned off.
"""

import ctypes
import os
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

VDD_ID = "ROOT\\MTTVDD"
VDD_INSTALL_URL = ("https://raw.githubusercontent.com/VirtualDrivers/Virtual-Display-Driver/master/"
                   "Community%20Scripts/silent-install.ps1")

if os.name == "nt":
    import ctypes.wintypes as wt

    user32 = ctypes.windll.user32

    class DISPLAY_DEVICEW(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("DeviceName", wt.WCHAR * 32), ("DeviceString", wt.WCHAR * 128),
                    ("StateFlags", wt.DWORD), ("DeviceID", wt.WCHAR * 128), ("DeviceKey", wt.WCHAR * 128)]

    class DEVMODEW(ctypes.Structure):  # display variant of the union
        _fields_ = [("dmDeviceName", wt.WCHAR * 32), ("dmSpecVersion", wt.WORD), ("dmDriverVersion", wt.WORD),
                    ("dmSize", wt.WORD), ("dmDriverExtra", wt.WORD), ("dmFields", wt.DWORD),
                    ("x", ctypes.c_long), ("y", ctypes.c_long),
                    ("dmDisplayOrientation", wt.DWORD), ("dmDisplayFixedOutput", wt.DWORD),
                    ("dmColor", ctypes.c_short), ("dmDuplex", ctypes.c_short), ("dmYResolution", ctypes.c_short),
                    ("dmTTOption", ctypes.c_short), ("dmCollate", ctypes.c_short), ("dmFormName", wt.WCHAR * 32),
                    ("dmLogPixels", wt.WORD), ("dmBitsPerPel", wt.DWORD),
                    ("dmPelsWidth", wt.DWORD), ("dmPelsHeight", wt.DWORD),
                    ("dmDisplayFlags", wt.DWORD), ("dmDisplayFrequency", wt.DWORD), ("_rest", wt.DWORD * 8)]

    class SHELLEXECUTEINFOW(ctypes.Structure):
        _fields_ = [("cbSize", wt.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wt.HWND), ("lpVerb", wt.LPCWSTR),
                    ("lpFile", wt.LPCWSTR), ("lpParameters", wt.LPCWSTR), ("lpDirectory", wt.LPCWSTR),
                    ("nShow", ctypes.c_int), ("hInstApp", wt.HINSTANCE), ("lpIDList", ctypes.c_void_p),
                    ("lpClass", wt.LPCWSTR), ("hkeyClass", wt.HKEY), ("dwHotKey", wt.DWORD),
                    ("hIcon", wt.HANDLE), ("hProcess", wt.HANDLE)]

ATTACHED, PRIMARY = 0x1, 0x4
DM_POSITION, DM_PELSWIDTH, DM_PELSHEIGHT = 0x20, 0x80000, 0x100000
CDS_UPDATEREGISTRY, CDS_SET_PRIMARY, CDS_NORESET = 0x1, 0x10, 0x10000000
ENUM_CURRENT_SETTINGS = -1


@dataclass
class Display:
    name: str            # \\.\DISPLAYn
    adapter: str         # e.g. "Virtual Display Driver"
    virtual: bool        # Virtual Display Driver
    attached: bool       # part of the desktop
    primary: bool
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0
    modes: set = field(default_factory=set)

    @property
    def right(self) -> int:
        return self.left + self.width


class DisplayError(Exception):
    pass


def displays() -> list[Display]:
    """Every display output: the attached ones with their position, the virtual one even when off."""
    out = []
    i = 0
    while True:
        d = DISPLAY_DEVICEW(cb=ctypes.sizeof(DISPLAY_DEVICEW))
        if not user32.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
            break
        i += 1
        virtual = d.DeviceID.upper().startswith(VDD_ID)
        attached = bool(d.StateFlags & ATTACHED)
        if not (attached or virtual):
            continue
        disp = Display(d.DeviceName, d.DeviceString, virtual, attached, bool(d.StateFlags & PRIMARY))
        if attached:
            m = DEVMODEW(dmSize=ctypes.sizeof(DEVMODEW))
            if user32.EnumDisplaySettingsW(d.DeviceName, ENUM_CURRENT_SETTINGS, ctypes.byref(m)):
                disp.left, disp.top, disp.width, disp.height = m.x, m.y, m.dmPelsWidth, m.dmPelsHeight
        j = 0
        m = DEVMODEW(dmSize=ctypes.sizeof(DEVMODEW))
        while user32.EnumDisplaySettingsW(d.DeviceName, j, ctypes.byref(m)):
            disp.modes.add((m.dmPelsWidth, m.dmPelsHeight))
            j += 1
        out.append(disp)
    return out


def real_and_virtual(ds: list[Display] | None = None) -> tuple[Display | None, Display | None]:
    """(the real screen the game opens on, the virtual screen). The real screen is the primary one,
    or the first real screen when the virtual one was made primary by mistake."""
    ds = displays() if ds is None else ds
    reals = [d for d in ds if d.attached and not d.virtual]
    real = next((d for d in reals if d.primary), reals[0] if reals else None)
    virts = [d for d in ds if d.virtual]  # the driver can expose several outputs: prefer one in use
    virt = next((d for d in virts if d.attached), next((d for d in virts if d.modes), virts[0] if virts else None))
    return real, virt


def _overlap(a: tuple, b: tuple) -> bool:
    """True when two (left, top, width, height) rectangles share some area."""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def make_room(real: Display, others: list[Display]) -> dict[str, tuple[int, int]]:
    """Positions of the other screens, relative to the real one, that leave its right side free for
    the virtual screen. When a screen is in the way, everything right of the real screen moves by the
    same distance, so those screens keep their arrangement. Screens left, above or below stay put."""
    w, h = real.width, real.height
    pos = {d.name: (d.left - real.left, d.top - real.top) for d in others}
    blockers = [pos[d.name][0] for d in others if _overlap((*pos[d.name], d.width, d.height), (w, 0, w, h))]
    if blockers:
        shift = 2 * w - min(blockers)
        pos = {name: (x + shift if x >= w else x, y) for name, (x, y) in pos.items()}
    return pos


def close_gap(virt: Display, others: list[Display]) -> dict[str, tuple[int, int]]:
    """New positions of the screens right of the virtual one once it is off: back by its width. Empty
    when there are none, or when they would land on another screen (they did not come from there)."""
    moved = [d for d in others if d.left >= virt.right]
    pos = {d.name: (d.left - virt.width, d.top) for d in moved}
    if any(_overlap((*pos[d.name], d.width, d.height), (o.left, o.top, o.width, o.height))
           for d in moved for o in others if o.name not in pos):
        return {}
    return pos


def _change(d: Display, fields: int, x=0, y=0, w=0, h=0, flags=0):
    m = DEVMODEW(dmSize=ctypes.sizeof(DEVMODEW), dmFields=fields, x=x, y=y, dmPelsWidth=w, dmPelsHeight=h)
    r = user32.ChangeDisplaySettingsExW(d.name, ctypes.byref(m), None, CDS_UPDATEREGISTRY | CDS_NORESET | flags, None)
    if r != 0:
        raise DisplayError(f"Windows refused the change for {d.adapter} ({d.name}), code {r}")


def _apply():
    r = user32.ChangeDisplaySettingsExW(None, None, None, 0, None)
    if r != 0:
        raise DisplayError(f"Windows could not apply the display change, code {r}")


def place_virtual() -> str:
    """Turn the virtual screen on if needed, give it the real screen's size and put it right of the
    real screen, which becomes (or stays) the primary one. Screens in the way move further right."""
    ds = displays()
    real, virt = real_and_virtual(ds)
    if virt is None:
        raise DisplayError("Virtual Display Driver is not installed")
    if real is None:
        raise DisplayError("no real screen found")
    size = (real.width, real.height)
    if size not in virt.modes:
        raise DisplayError(f"the virtual screen has no {size[0]}x{size[1]} mode")
    others = [d for d in ds if d.attached and d.name not in (real.name, virt.name)]
    room = make_room(real, others)
    pushed = [d for d in others if room[d.name][0] != d.left - real.left]
    # positions are relative to the primary screen, so set the real one first at (0, 0). Every other
    # screen gets its place too: Windows would otherwise resolve overlaps its own way
    _change(real, DM_POSITION, 0, 0, flags=CDS_SET_PRIMARY)
    for d in others:
        if room[d.name] != (d.left, d.top):
            _change(d, DM_POSITION, *room[d.name])
    _change(virt, DM_POSITION | DM_PELSWIDTH | DM_PELSHEIGHT, real.width, 0, *size)
    _apply()
    real2, virt2 = real_and_virtual()
    if not (virt2 and virt2.attached and (virt2.left, virt2.top, virt2.width, virt2.height) == (real2.right, real2.top, *size)):
        raise DisplayError("the virtual screen did not move: place it in Settings > System > Display")
    return f"virtual screen on, {size[0]}x{size[1]}, right of the {real2.adapter} screen" + \
        (f" ({len(pushed)} other screen(s) moved further right until it is turned off)" if pushed else "")


def turn_off_virtual() -> str:
    """Detach the virtual screen from the desktop (the driver stays installed), and bring back the
    screens that place_virtual() moved further right."""
    ds = displays()
    real, virt = real_and_virtual(ds)
    if virt is None or not virt.attached:
        return "virtual screen already off"
    _change(virt, DM_POSITION | DM_PELSWIDTH | DM_PELSHEIGHT, 0, 0, 0, 0)
    if real and real.primary and (virt.left, virt.top) == (real.right, real.top):
        others = [d for d in ds if d.attached and d.name not in (real.name, virt.name)]
        back = close_gap(virt, others)
        for d in others:
            if d.name in back:
                _change(d, DM_POSITION, *back[d.name])
    _apply()
    return "virtual screen off"


def run_elevated(exe: str, params: str, show: int = 1) -> int:
    """Run a program as administrator (UAC prompt), wait for it and return its exit code."""
    info = SHELLEXECUTEINFOW(cbSize=ctypes.sizeof(SHELLEXECUTEINFOW), fMask=0x40,  # NOCLOSEPROCESS
                             lpVerb="runas", lpFile=exe, lpParameters=params, nShow=show)
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(info)):
        if ctypes.GetLastError() == 1223:
            raise DisplayError("cancelled at the administrator prompt")
        raise DisplayError(f"could not start {exe} as administrator ({ctypes.GetLastError()})")
    k32 = ctypes.windll.kernel32
    k32.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
    code = wt.DWORD()
    k32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
    k32.CloseHandle(info.hProcess)
    return code.value


UNINSTALL_PS = r"""
$ErrorActionPreference = 'Continue'
$devs = Get-PnpDevice | Where-Object { $_.HardwareID -contains 'Root\MttVDD' }
foreach ($d in $devs) {
    $inf = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_DriverInfPath).Data
    pnputil /remove-device $d.InstanceId
    if ($inf) { pnputil /delete-driver $inf /uninstall /force }
}
"""


def vdd_present() -> bool:
    """True while the Virtual Display Driver device exists (Windows may list its output until then)."""
    import subprocess
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                          "@(Get-PnpDevice | Where-Object { $_.HardwareID -contains 'Root\\MttVDD' }).Count"],
                         capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return out.stdout.strip() not in ("", "0")


def uninstall_vdd() -> str:
    """Turn the virtual screen off, then remove the Virtual Display Driver device and its driver
    package (admin). "Install (admin)" in setup.py puts it back."""
    if not vdd_present():
        return "Virtual Display Driver is not installed"
    turn_off_virtual()
    script = Path(tempfile.gettempdir()) / "vdd-uninstall.ps1"
    script.write_text(UNINSTALL_PS)
    run_elevated("powershell.exe", f'-NoProfile -ExecutionPolicy Bypass -File "{script}"', show=0)
    if vdd_present():
        raise DisplayError("the virtual screen is still there: remove \"Virtual Display Driver\" in Device Manager")
    return "Virtual Display Driver uninstalled"


def install_vdd() -> str:
    """Install Virtual Display Driver with its project's silent-install script (admin)."""
    if vdd_present():
        return "Virtual Display Driver already installed"
    script = Path(tempfile.gettempdir()) / "vdd-silent-install.ps1"
    with urllib.request.urlopen(VDD_INSTALL_URL, timeout=60) as r:
        script.write_bytes(r.read())
    code = run_elevated("powershell.exe", f'-NoProfile -ExecutionPolicy Bypass -File "{script}"')
    if not vdd_present():
        raise DisplayError(f"the install script ended (code {code}) but the virtual screen is not there")
    return "Virtual Display Driver installed"
