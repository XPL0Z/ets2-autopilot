# ETS2 Autopilot

A small deep-learning autopilot for **Euro Truck Simulator 2**. A convolutional neural network looks at the road in a screenshot and predicts the steering angle. A Python script then drives the truck in the game with that prediction.

This started as a school project for a machine-learning course (module CIE 259). The course is over and the project goes on as a personal experiment.

> **Status:** experimental. The model learns something real (it beats the "always drive straight" baseline by about 25 % in turns), but it does not drive cleanly in the game yet. See [Current limitations](#current-limitations).

## How it works

The approach is **behavioral cloning**: the network imitates recorded human driving. It is the same idea as NVIDIA's 2016 paper *End to End Learning for Self-Driving Cars*.

```
 ETS2 screen ──► crop the road ──► PilotNet (CNN) ──► steering ──► virtual controller ──► ETS2
 (1920×1080)      (256×64 RGB)       ~300k params       [-1, 1]      (closed loop on telemetry)
```

1. **Data.** [`ryangowe/ets2-dataset`](https://huggingface.co/datasets/ryangowe/ets2-dataset) on Hugging Face provides screen recordings (1920×1080, 10 FPS, interior camera) synchronized with game telemetry from the SCS SDK plugin. The label is `truck.gameSteer`, the effective steering, roughly in [-1, 1].
2. **Preprocessing** (`prepare.py`). Each frame is cropped to a road band **below the mirrors and above the steering wheel**. The wheel turns with the steering, so leaving it visible would let the model read the answer off the image. The crop is downscaled to 256×64. Frames where the truck is stopped or the game is paused are dropped during training.
3. **Model** (`train.py`). PilotNet (5 convolutional layers, 4 fully connected) with batch normalization, ELU and dropout. Straight road is 75 % of the data, so batches are drawn with weighted sampling to show more turns. Brightness and contrast jitter is applied as augmentation. There is no horizontal flip, because traffic drives on the right. The checkpoint is selected on **validation MAE in turns** (|steer| > 0.05), since the overall MAE is dominated by straight road, but only among the epochs whose overall MAE beats the "always straight" baseline: otherwise a model that weaves on straight road can win on turns alone. The frames stay in CPU memory and only each batch goes to the GPU, so training does not slow down when another app uses the GPU.
4. **Driving** (`drive.py`, Windows). Captures the screen with `mss`, runs the same crop, predicts, and sends the result through a virtual Xbox 360 controller (`vgamepad` / ViGEmBus). On the test setup, ETS2 interpreted the stick as a steering *speed* rather than an angle. Steering is therefore closed-loop: a proportional controller compares the predicted steering with the real `gameSteer` read from the telemetry shared memory, and moves the stick until they match.

## Results

Trained on 81 sessions (68,390 frames) and validated on 21 other sessions (15,926 frames). 30 epochs take about 15 s each on an RTX 5070 Laptop GPU, versus 2 to 5 min each on a laptop CPU.

| Model | Val MAE (all frames) | Val MAE in turns |
|---|---|---|
| "Always straight" baseline | 0.0307 | 0.181 |
| First model (16 sessions, CPU) | – | 0.166 |
| **Final model** (81 sessions, epoch 26) | **0.0266** | **0.136** |

![Error in turns](figures/turn_error.png)

Training loss keeps decreasing while validation error levels off around 0.137. The model has learned what it can from this data and architecture:

![Overfitting](figures/overfitting.png)

The trained weights are in `models/pilotnet.pt` (1.2 MB) and the per-epoch history is in `models/history.csv`.

## Usage

Requires **Python 3.14** (`prepare.py` uses the stdlib `compression.zstd` module; on 3.13 or older, `pip install zstandard`). Install PyTorch separately, as explained in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu130   # or /whl/cpu

# 1. Download some shards (each ~1 GB) into ets2-dataset/
#    https://huggingface.co/datasets/ryangowe/ets2-dataset

# 2. Extract to compressed .npz files (cropped frames + labels)
python prepare.py ets2-dataset/ets2-train-00000{0..3}.tar --split train
python prepare.py ets2-dataset/ets2-val-000000.tar --split val

# 3. Train (auto-selects CUDA, Intel XPU or CPU)
#    -> models/pilotnet.pt (best epoch), models/pilotnet_last.pt (last epoch), models/history.csv
#    Each epoch prints its time and its gain over the "always straight" baseline; at the end,
#    the error of the best epoch for day, night (high beam on) and rain (wipers on).
python train.py --epochs 30

# Own recordings: spread the validation sessions over the whole recording instead of
# taking the last ones (otherwise the validation can be all night, for example)
python prepare.py recordings/*.tar --split train --out data/own
python split_val.py data/own --parts 6 --per-part 2

# 4. Plot the training curves into figures/
python plot_history.py
```

### Driving in the game (Windows)

1. Install the [SCS telemetry plugin](https://github.com/RenCloud/scs-sdk-plugin) (`scs-telemetry.dll`, revision 12) into `<ETS2>\bin\win_x64\plugins\`.
2. `pip install vgamepad` and accept the ViGEmBus driver installation.
3. In-game settings: interior camera, FOV 71, 16:9 fullscreen on the primary monitor, **lane assist off** (otherwise the game drives instead of the model).
4. Run the scripts **from a terminal on the Windows desktop**. Over SSH, the screen capture comes back black.

```bat
python drive.py --check       :: saves check_full.jpg / check_crop.jpg to verify the crop
python drive.py --pad         :: sweeps the virtual stick so ETS2 can detect and bind it
python drive.py --calibrate   :: measures stick -> wheel response (truck parked)
python drive.py               :: drive: F8 toggles the autopilot, F10 quits
```

Every run writes a CSV log (`drive_YYYYMMDD_HHMMSS.csv`) with the prediction, stick position, in-game steering, speed and loop time.

### Recording your own data (Windows)

`record.py` records driving sessions in the dataset format, readable by `prepare.py` as is. With a virtual monitor and ETS2's multi-monitor mode, it also records three extra 120° cameras (`front`, `left`, `right`) covering 360° around the truck, while your own screen looks unchanged.

The easiest way is the setup window: `python setup.py`, click **Fix all** once, start ETS2, then click **Start recording** (or press F9) and drive in the interior camera with lane assist off. From a terminal:

```bat
python record.py --check --layout layout.json   :: check where each view lands
python record.py --layout layout.json           :: F9 starts/stops recording, F10 quits, F11 undoes the last minute
```

The quick start, the full setup (virtual monitor, game settings, view configuration) and the output format are in [docs/recording.md](docs/recording.md).

**Sharing.** Optionally shrink them about 5× with `python compress.py recordings --verify` (AV1, into `recordings_compressed/`, still readable by `prepare.py`, needs ffmpeg with `libsvtav1`). Upload the `.tar` files (Google Drive, OneDrive, SwissTransfer, Hugging Face...) and send the link with the [*Share recordings* form](https://github.com/XPL0Z/ets2-autopilot/issues/new?template=share-recordings.yml). Step by step in [docs/recording.md](docs/recording.md#sharing-your-recordings).

`python prepare.py recordings/*.tar --split train --pano` turns the three views into a 360° panorama aligned with the truck (512×64). The views follow the driver's head, which ETS2 turns by up to 30–45° in curves. The panorama undoes that using the head angles from the telemetry. Details in [docs/recording.md](docs/recording.md#360-panorama-preparepy---pano).

## Current limitations

- **The labels come partly from the game's own assistant.** The dataset was recorded with ETS2's lane assist on, so the model partly imitates the game AI rather than a human driver.
- **Weak model.** A turn MAE of 0.136 against 0.181 for the baseline is a real but modest gain. The truck still weaves in the game.
- **Indirect control.** The path from virtual controller to Windows to ETS2 bindings adds a dead zone, an offset neutral and speed-based steering, hence the closed-loop workaround.
- **Steering only.** The throttle is left to cruise control and there is no braking.
- **No sense of time.** Each frame is processed on its own.

## Roadmap

- [ ] **Direct input plugin.** Write an SCS SDK *input* plugin (`scs_input_init`) that registers a virtual device whose axes are fed from shared memory. That gives absolute, exact steering with no controller emulation.
- [x] **Own recordings.** `record.py` records screen and telemetry in the dataset format ([docs/recording.md](docs/recording.md)).
- [x] **Contribution guide** so others can share recordings ([docs/recording.md](docs/recording.md#sharing-your-recordings)).
- [ ] **Pretrained backbone.** Compare ResNet-18 / MobileNetV3 (ImageNet) against the PilotNet baseline.
- [x] **Multi-view recording.** ETS2's multi-monitor mode renders three 120° cameras (front, left, right) on a virtual monitor.
- [x] **Head-corrected 360° panorama.** `prepare.py --pano` builds a truck-aligned panorama from the extra views.
- [ ] **Multi-view model.** Feed the panorama to the network next to (or instead of) the cropped driver's view.
- [ ] **Temporal context** (frame stacking or a GRU), then throttle and brake outputs.

## Repository layout

```
prepare.py        dataset shards (.tar) -> data/processed/{train,val}/*.npz (+ 360 panorama with --pano)
train.py          PilotNet definition + training loop
split_val.py      spread the validation sessions over a recording (train/val folders of .npz)
drive.py          in-game inference, calibration and closed-loop steering (Windows)
record.py         record your own sessions in the dataset format, with extra views (Windows)
setup.py          setup assistant for record.py: checks and fixes every setup step (Windows)
setup_display.py  virtual screen handling for setup.py
compress.py       re-encode recorded shards in AV1 before uploading them
layout.json       where each recorded view sits on the captured desktop
multimon_config.sii  ETS2 multi-monitor views (front, left, right), copied into Documents\
plot_history.py   training curves -> figures/
docs/             setup guides (recording.md: recording and sharing)
.github/          issue form for sharing recordings
models/           trained weights + training history
figures/          plots used in this README
```

The dataset and extracted data are not included. They are tens of GB, and the dataset has its own license on Hugging Face.

## Contributing

Contributions are very welcome, **especially driving data**. Better data is what this project needs most. The current model learns from a dataset recorded with ETS2's lane assist on. Human driving recorded with lane assist off would make a real difference, as would varied roads, weather, night driving, trucks and camera setups.

Other welcome contributions:

- the SCS SDK input plugin for direct steering (see the [Roadmap](#roadmap));
- model experiments (pretrained backbones, temporal context, multi-view);
- testing `drive.py` on other setups and reporting how it behaves;
- bug reports and fixes.

To share driving data, follow the [quick start](docs/recording.md#quick-start): set up once with `python setup.py`, record, upload the `.tar` files and send the link with the [*Share recordings* form](https://github.com/XPL0Z/ets2-autopilot/issues/new?template=share-recordings.yml). For anything else, feel free to open an issue to say what you would like to work on.

## License

The code is released under the [MIT License](LICENSE). The dataset is not part of this repository and keeps its own license.

## Acknowledgements

- Dataset: [ryangowe/ets2-dataset](https://huggingface.co/datasets/ryangowe/ets2-dataset)
- Telemetry: [RenCloud/scs-sdk-plugin](https://github.com/RenCloud/scs-sdk-plugin)
- Model: Bojarski et al., *End to End Learning for Self-Driving Cars*, NVIDIA, 2016
- Virtual controller: [vgamepad](https://github.com/yannbouteiller/vgamepad) / ViGEmBus
