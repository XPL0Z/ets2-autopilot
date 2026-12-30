# Recording your own driving data

`record.py` records ETS2 sessions in the same format as [`ryangowe/ets2-dataset`](https://huggingface.co/datasets/ryangowe/ets2-dataset), so `prepare.py` reads them without changes. On top of the driver's view, it can record three extra cameras that cover **360° around the truck**. The player's screen looks exactly as usual while this happens.

```
 Real screen (what you see)          Virtual screen (never displayed)
┌──────────────────────────┐  ┌─────────────────┬─────────────────┐
│                          │  │      front      │                 │
│           main           │  │  -60° … +60°    │     (empty)     │
│   your usual view, any   │  ├─────────────────┼─────────────────┤
│         camera           │  │      left       │      right      │
│                          │  │  +60° … +180°   │  -60° … -180°   │
└──────────────────────────┘  └─────────────────┴─────────────────┘
        1920×1080                    3 views of 960×540, 120° each
```

- `front` shows the road ahead with no cabin, wheel or head movement in the way.
- `left` and `right` show crossing traffic at junctions and the blind spots.

## Quick start

For a Windows PC with ETS2 and [Python 3.14](https://www.python.org/downloads/):

1. **Get the code.** `git clone https://github.com/XPL0Z/ets2-autopilot`, or *Code → Download ZIP* on GitHub and unzip it.
2. **Set up, once.** Start ETS2 once if it never ran on this PC, then close it. In the code folder, run `python setup.py`, click **Fix all**, and accept the administrator prompt for the virtual screen. It installs the telemetry plugin, the Python packages and ffmpeg itself. Every line should turn green. Details in [Setup](#setup-windows-once).
3. **Start ETS2**, load your profile and sit in the **interior camera (key 1)** with **lane assist off**.
4. **Record.** Click **Start recording** in the setup window, or press **F9**, and drive normally. Press F9 before leaving the interior camera, and again when you are back. Details in [Recording](#recording).
5. **Share.** Click **Open recordings folder**, upload the `.tar` files (optionally shrunk with `compress.py`) and send the link through the [*Share recordings* form](https://github.com/XPL0Z/ets2-autopilot/issues/new?template=share-recordings.yml). Details in [Sharing your recordings](#sharing-your-recordings).

Click **Back to normal play** in the setup window when you want to play without recording.

## How it works

ETS2 has a custom multi-monitor mode (`r_multimon_mode 4`) that renders several cameras into one game window, each described in `Documents\Euro Truck Simulator 2\multimon_config.sii`. A **virtual monitor** is added to the right of the real one, and the game window is stretched over both (3840×1080). The driver's view lands on the real screen. The extra cameras land on the virtual screen, which nobody sees. `record.py` captures only the game window's rectangle (`capture` in `layout.json`) and cuts it into views as described there. The PC's other screens, if any, are not captured.

## Setup (Windows, once)

**The easy way:** `python setup.py` opens a window that checks each step below and fixes it in one click ("Fix all" does them all). It also shows the game's live state, captures a test frame with the views outlined (like `record.py --check`), turns the virtual screen on and off, uninstalls it ("Uninstall"), and "Back to normal play" restores your game settings. Installing the virtual display driver asks for administrator rights. The game files it edits are backed up once as `config.cfg.bak` and `multimon_config.sii.bak`, and `config.cfg` is only changed while the game is closed (the game rewrites it when it quits).

From a terminal: `python setup.py --check` prints the checks, `--fix all` (or `--fix plugin config ...`) fixes them, `--undo` goes back to normal play, `--remove-virtual` uninstalls the virtual screen driver.

Any 16:9 main screen works: the virtual screen gets the same size, and the game window and `layout.json` follow (for example 5120×1440 and 1280×720 views on a 2560×1440 screen). The steps below describe the 1920×1080 case.

**Several screens:** the game uses the primary screen, and the virtual one must touch its right side. If another screen is already there, `setup.py` moves it (and those beyond it) further right while the virtual screen is on, and "Turn off" or "Back to normal play" brings it back. Meanwhile the mouse crosses the invisible virtual screen on its way to that screen. Screens on the left, above or below do not move.

1. **Telemetry plugin.** Install [`scs-telemetry.dll`](https://github.com/RenCloud/scs-sdk-plugin) (revision 12) into `<ETS2>\bin\win_x64\plugins\`.
2. **Python packages.** `pip install mss opencv-python numpy`, plus `pip install zstandard` on Python 3.13 or older (3.14 has `compression.zstd` built in).
3. **ffmpeg** (recommended, gives H.264 like the dataset): `winget install Gyan.FFmpeg`. Without it, videos fall back to OpenCV `mp4v`.
4. **Virtual monitor.** Install [Virtual Display Driver](https://github.com/VirtualDrivers/Virtual-Display-Driver) (its `Community Scripts/silent-install.ps1` works from an admin PowerShell). In Windows display settings, choose **Extend**, set the virtual screen to **1920×1080** and place it **to the right** of the main screen, touching it with the tops aligned (drag any other screen on that side further right). `Win+P` → *PC screen only* turns it off again.
5. **Game settings.** With the game closed, set these in `Documents\Euro Truck Simulator 2\config.cfg`:
   ```
   uset r_multimon_mode "4"
   uset r_fullscreen "0"
   uset r_windowed_borderless "1"
   uset r_mode_width "3840"
   uset r_mode_height "1080"
   ```
   Optionally `g_developer "1"` and `g_console "1"` to get the console.
6. **Views.** Copy `multimon_config.sii` from this repository into `Documents\Euro Truck Simulator 2\`, and `layout.json` next to `record.py`.

## Recording

**The easy way:** in the `python setup.py` window, click **Start recording**. The "Recording" box shows whether a session is being recorded and for how long, whether the game is paused, how many sessions were kept or dropped (and why), and the size of the current `.tar`. F9, F10 and F11 keep working while you drive, the "Lane assist is ON" box is saved with the sessions, and "Open recordings folder" opens `recordings\`. Closing the window saves the current session first. While recording, the window stops moving the screens and `layout.json` around (the recorder keeps the game window in place itself).

Or from a terminal **on the Windows desktop** (over SSH the capture is black):

```bat
python record.py --check --layout layout.json   :: saves check_layout.jpg with every view outlined
python record.py --layout layout.json           :: F9 starts/stops recording, F10 quits, F11 undoes the last minute
python record.py --layout layout.json --seconds 60   :: records 60 s without hotkeys
```

- Drive in the **interior camera (key 1)**: the extra views are attached to the active camera, so other cameras move them around. **Press F9 before switching to another camera**, and F9 again once back in the interior camera: nothing detects the camera for you (see Known limitations).
- Turn **lane assist off**, so the labels come from you and not from the game.
- **Use the turn signals** like on a real road: before every turn, exit, lane change and roundabout exit. They are recorded with the rest of the telemetry and tell the model where you meant to go at an intersection. The current state shows in the status line (`left`, `right`, `hazard`, and `wipers`).
- **Turn the wipers on when it rains** and the **lights on at night**: the SDK gives no weather, so the wipers are the only rain label.
- **Set a GPS route** when you can: the distance and time left on the route are recorded.
- Steer with a **gamepad or a wheel**. Keyboard steering jumps straight between 0 and ±1, which makes step-shaped labels, so it is not recorded. The raw steering input in the telemetry (`truck.input.steering`, `userSteer`) tells them apart: a jump 0 ↔ ±1 (or +1 ↔ −1) within one tick is a key press and cuts the session at once; 3 values between 0 and 1 within 3 s mean a stick or wheel and recording resumes. At start, nothing is recorded until the stick or wheel moves. A very fast flick of a gamepad stick can look like a key press: recording then pauses until the stick moves again.
- A session is cut when the game pauses, when telemetry is lost, when you steer with the keyboard, after 90 s, or when the game window has to be moved back in place. Sessions shorter than 15 s are dropped.
- **F11 after a crash** (or any bad driving) throws away the last 60 s of recording (`--undo-seconds` to change it): the current session, and the sessions already written to the `.tar` during that minute. A session that started earlier is shortened, and kept if it still lasts 15 s. Recording then stops: press F9 once the truck is back on the road.
- Shards go to `recordings\ets2-own-<date>-NNNNNN.tar` (about 1 GB each).

## Sharing your recordings

Recordings from other players are the most useful contribution to this project: other roads, weather, night, trucks and driving styles. Sharing takes three steps.

**1. Pick the files.** Everything is in `recordings\` (**Open recordings folder** in the setup window). Share the `.tar` files as they are: each one holds whole sessions, and they need no renaming, zipping or conversion. A session is added to its `.tar` only once it is finished, so every `.tar` is complete, even after a crash. Leave out the `_tmp` folder, which only holds the session being recorded.

**2. Upload them** wherever you like, as long as the link downloads without an account:

| Service | Free size | Notes |
|---|---|---|
| [Google Drive](https://drive.google.com) | 15 GB | Share → *Anyone with the link* |
| [OneDrive](https://onedrive.live.com) | 5 GB | Share → *Anyone with the link can view* |
| [SwissTransfer](https://www.swisstransfer.com) | 50 GB per transfer | no account, link expires after 30 days at most |
| [Hugging Face](https://huggingface.co/new-dataset) | unlimited for public datasets | create a dataset and drag the `.tar` files into *Files → Add file → Upload files* |

Plan about **10 GB per hour of driving** with the three extra views (a 41 s session is about 110 MB). Several short uploads are fine.

**Optional: make them about 5× smaller first.** `python compress.py recordings --verify` re-encodes the videos in AV1 into `recordings_compressed\` (about 2 GB per hour instead of 10), with no visible loss on the road crop the model uses. `prepare.py` reads the result unchanged. Upload the files from `recordings_compressed\` instead. It needs ffmpeg with `libsvtav1` and takes about 2 minutes per minute of driving.

**3. Send the link** with the [*Share recordings* form](https://github.com/XPL0Z/ets2-autopilot/issues/new?template=share-recordings.yml) on GitHub (a free GitHub account is needed). It asks for the link and a few details to check against the files: lane assist on or off, gamepad or wheel, and anything special (night, rain, a new map). Without GitHub, open any issue or contact the maintainer with the same information.

**What the files contain.** Only the game: `record.py` captures the game window's rectangle (the real screen and the virtual one), never your other screens or other windows. If a notification, overlay or chat window sits on top of the game while you record, it is in the video too, so close them first. The telemetry and metadata hold the truck, job and game state and the recording settings. The metadata also names your ETS2 profile folder (your profile name in hexadecimal) and your controllers as `controls.sii` lists them (device IDs), to tell players and devices apart. There is no Windows user name or other PC information.

By sharing, you agree that the recordings can be used to train and evaluate the models of this project and be redistributed with it.

## Output format

Each session is a group of files sharing one key inside a WebDataset `.tar`:

| Member | Content |
|---|---|
| `{key}.mp4` | main view, 1920×1080, 10 FPS (the same member as the dataset) |
| `{key}.bin.zst` | one raw 32 KiB SCS telemetry block per frame, zstd-compressed |
| `{key}.json` | `plugin_revid`, `sdk_version_*`, `hfov_deg`, plus `views`, `view_fov_deg`, `view_angles`, `lane_assist`, `input_device`, `source` |
| `{key}.front.mp4`, `{key}.left.mp4`, `{key}.right.mp4` | extra views, 960×540, frame-aligned with the telemetry |

`prepare.py` only reads the first three members, so these shards mix freely with the dataset shards.

### Steering device and settings (`input_device`)

The label is the truck's wheel angle, so recordings from a gamepad, a wheel or another player mix well. What differs is the driving feel: dead zone, sensitivity, non-linearity. To tell recordings apart (and filter or balance them), `record.py` reads the ETS2 profile used last at the start of every session and stores in the `.json`:

| Key | Content |
|---|---|
| `device_guess` | `gamepad` (Steam Input or XInput), `directinput` (a wheel or a gamepad), `mouse` or `keyboard`, from the steering binding |
| `steer_axis`, `steer_device` | the steering binding (`joy.x`) and the device behind it (`steam.fusion`, `di8.'{...}'`) |
| `devices` | every input device of the profile |
| `steering` | `controls.sii` constants: dead zone `c_steer_dz`, non-linearity `c_steer_func`, invert `c_jisteer`, sensitivities `c_rsteersens` / `c_asteersens`, relative steering `c_relatsteer`, mouse steering, pedal dead zones, force feedback |
| `config` | `g_steer_autocenter` and `g_steer_anim_range` from `config_local.cfg` |
| `profile` | the profile folder name |

The settings are printed when `record.py` starts. Keep the same device and settings within one recording run.

### Telemetry labels in the `.npz`

Every frame stores the full 32 KiB telemetry block, so no format change is needed to get more labels, and older recordings have them too. `prepare.py` writes these arrays to every `.npz`, one value per frame (offsets in the block of [scs-sdk-plugin](https://github.com/RenCloud/scs-sdk-plugin) revision 12, all checked on real recordings):

| Array | Type | Offset | Content |
|---|---|---|---|
| `steer` | float32 | 972 | effective steering (`gameSteer`), about [-1, 1] |
| `throttle`, `brake` | float32 | 976, 980 | `gameThrottle`, `gameBrake`, [0, 1] |
| `speed` | float32 | 948 | m/s, negative when reversing |
| `paused` | bool | 4 | game paused |
| `blinker_left`, `blinker_right` | bool | 1578, 1579 | turn signal lever (`blinkerLeftActive` / `blinkerRightActive`): stays `True` the whole time the signal is on, it does not flash |
| `hazard` | bool | 1588 | hazard lights (1586 next to it is the brake light) |
| `wipers` | bool | 1577 | wipers on: the only rain hint, the SDK has no weather |
| `lights_low`, `lights_high` | bool | 1583, 1584 | low and high beam |
| `speed_limit` | float32 | 1068 | m/s, -1 when no limit is known |
| `cruise_on`, `cruise_speed` | bool, float32 | 1589, 988 | cruise control active and its set speed (m/s) |
| `gear` | int32 | 504 | engaged gear: negative = reverse, 0 = neutral |
| `parking_brake` | bool | 1566 | parking brake on |
| `game_time` | uint32 | 64 | in-game minutes since the start; `game_time % 1440` is the time of day (day / night) |
| `route_distance`, `route_time` | float32 | 1060, 1064 | GPS route left, metres and seconds (0 without a route) |
| `pos_x`, `pos_y`, `pos_z` | float64 | 2200 | truck world position, metres (`y` = up) |
| `heading` | float32 | 2224 | truck world heading, degrees, + = left, unwrapped over the session (a difference between two frames is the angle turned) |

The flashing lamps (`blinkerLeftOn` / `blinkerRightOn`, 1580/1581) are left out: they say nothing more than the lever. On two real sessions, the distance from `pos_x`/`pos_z` matched the speed integrated over time within 1 %.

## 360° panorama (`prepare.py --pano`)

```bash
python prepare.py recordings/ets2-own-*.tar --split train --pano
```

For sessions that have the `front`, `left` and `right` views, each `.npz` also gets:

| Array | Shape | Content |
|---|---|---|
| `pano` | (N, 64, 512, 3) uint8 | RGB panorama around the truck, 0.7° per pixel, from 35° below to 10° above the horizon |
| `head_yaw` | (N,) float32 | driver's head heading in degrees (+ = left), from `truck_fp.headOffset` |
| `head_pitch` | (N,) float32 | driver's head pitch in degrees (+ = up), about −9° by default |
| `pano_ok` | (N,) bool | `False` when more than 1.5% of the panorama outside the rear sector had to be filled in, because the head looked too far up or down (outside about −18° to +4°) for the views to cover it: leave those frames out of training |

The middle column looks straight ahead of the truck, the left half is the left side, and both edges look straight behind. Sessions without extra views (like the Hugging Face dataset) are extracted as before.

**Why a corrected panorama.** The extra views are attached to the driver's head, and ETS2 turns the head on its own in curves, by up to 30–45°. Without correction, the "front" view does not look straight ahead exactly when it matters most. The telemetry records the head angles in every frame, so `prepare.py` undoes the rotation: each panorama pixel is a fixed direction relative to the truck, rotated into the head frame and looked up in whichever view sees it closest to its center.

```
truck direction (azimuth, elevation)
      │  rotate by the head (yaw, pitch) from the telemetry
      ▼
head-frame direction ──► front / left / right camera (heading, pitch, 120° FOV) ──► pixel
```

**How well it works.** On a real 41 s session with 12 head turns of 4–11°, the uncorrected panorama jumped by about 7° on each turn. The corrected one moved by 1.3° on average, close to the truck's own rotation in those curves. Head telemetry and video are in sync (no frame lag).

**Limits.**

- The cameras sit about 2.5 m in front of the head and swing with it. The panorama ignores this: exact for distant scenery, a little off for objects a few metres away.
- The views are tilted down, so their top corners leave gaps where they meet: up to about 20° wide straight behind the truck (hidden by the trailer anyway) and 1–3 columns at ±60° near the horizon. They are filled from neighbouring pixels.
- In one session, the head heading read 31° for the first 2 seconds while the image did not move, then dropped to 0. Treat the first seconds of a session with care.
- The view orientations are stored by `record.py` in the session metadata (`view_angles`, `view_fov_deg`). Older recordings use the defaults of `multimon_config.sii`.

## ETS2 multimon facts (measured, version 1.62)

Some of these contradict the official [multimon documentation](https://eurotrucksimulator2.com/multimon_config.php):

- `multimon_config.sii` is read **only when the game starts**. `multimon reload` does not re-read it. To change a view in a running game, use the console: `multimon set <view> <attribute> <value>` (vectors as `(x, y, z)`), then `multimon save`.
- At most **4 views** are rendered (main + 3). A 5th one stays black.
- `normalized_y` is measured from the **top** of the window.
- Camera offsets are relative to the **active camera**: `+z` is backwards (negative is forward), positive `pitch_offset` looks up, positive `heading_offset` turns left.
- In the interior camera, the active camera is the driver's head. The extra views follow the seat position (`truck_fp.headOffset` x/y/z, recorded in every frame) and turn with the head (`headOffset` rotation, corrected by `prepare.py --pano`).
- The extra views do not draw your own truck, so side cameras see "through" the trailer.
- The game shrinks its window back to the main monitor at startup and on `multimon reload`. `record.py` moves it back to `game_window` from `layout.json`.

## Known limitations

- Recording outside the interior camera produces wrong extra views, and pausing is up to you (F9). Automatic detection was measured and dropped: no telemetry value tells the active camera (the head offset is the same in every camera), and watching the camera keys missed 10 of 13 switches. A rule on the main view's dark roof and dashboard reached 99 % in daylight with one truck, but would need checking at night and with other cabins.
- With `r_multimon_mode 4`, the game starts in a squeezed window until `record.py` (or `--check`) stretches it.
- The three extra views cost some FPS, not measured yet.
- On a laptop, about 5–10 % of frames are captured slightly late. Frames and telemetry stay paired one to one.
