# Raspberry Pi / Hailo-8: first hardware experiment

## Verified device, 5 December 2026

Raspberry Pi 5 Model B Rev 1.1, 16 GB RAM, Raspberry Pi OS / Debian 13 Trixie,
aarch64, kernel `6.18.65+rpt-rpi-2712`. AI HAT+ 26 TOPS, HAILO8.
HailoRT, PCIe driver, Python binding and device firmware: 4.23.0.
`hailo-all`: 5.1.1. DKMS reports the driver installed for the running kernel.
After reboot, HAILO8 firmware 4.23.0 was detected again and a one-image smoke
run completed (10.39 ms decoded-image total; not used for the 100-image metrics).

The host is `hailopi.local`, SSH user `project`. Passwords and Wi-Fi credentials
are intentionally absent from this repository. Connect from Windows:

```powershell
ssh project@hailopi.local
```

In VS Code install Microsoft Remote - SSH, run **Remote-SSH: Connect to Host**,
choose `project@hailopi.local`, then open `/home/project/hailo-rfdetr-project`.
Remote terminals execute on the Pi, not on Windows. The checked-in `.code-workspace`
contains Windows interpreter paths; open the remote folder directly and select
`.venv-hailo/bin/python` for hardware scripts.

For local hardware-free tests, install `python -m pip install -e ".[test]"` and run
`python -m unittest discover -s tests -v`. The test extra adds Pillow.

The repository is private. The first Pi checkout was transferred from the laptop
as a Git bundle, preserving history, then its origin was set to the GitHub URL.
GitHub authentication on the Pi is not configured; future pulls require the team's
normal private-repository authentication. SSH to the Pi does not authenticate GitHub.

## Reproduce the hardware baseline

On a fresh compatible Raspberry Pi OS installation:

```bash
sudo apt update
sudo apt install -y dkms hailo-all git python3-venv python3-pip
sudo reboot
```

After reconnecting:

```bash
hailortcli fw-control identify
cd ~/hailo-rfdetr-project
python3 -m venv --system-site-packages .venv-hailo
.venv-hailo/bin/python -m pip install 'Pillow==11.1.0' 'pycocotools==2.0.11'
mkdir -p models
curl -fL --retry 2 -o models/yolov8n-hailo8-v2.16.0.hef https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.16.0/hailo8/yolov8n.hef
hailortcli parse-hef models/yolov8n-hailo8-v2.16.0.hef
.venv-hailo/bin/python scripts/guarded_run.py --output-dir artifacts/yolo-quick-guard -- .venv-hailo/bin/python scripts/run_hailo_yolo.py --limit 10 --skip-render --output-dir artifacts/yolo-quick
```

Do not install the Windows RF-DETR lock into this environment. It uses system
NumPy 2.2.4 and the system Hailo Python binding. The HEF must target **HAILO8**,
not HAILO8L/HAILO10. The vendor model is not a HEF compiled by our team; its
source/version/hash are recorded in the experiment summary. Model/image licenses
continue to apply; weights are downloaded locally and not redistributed in Git.

The script uses RGB uint8, 640×640 centered letterbox with padding114 and bilinear
resize. HailoRT's 80-class NMS output is mapped to official sparse COCO category
IDs and reversed through the exact rounded resize/padding geometry. Confidence
cutoff 0.001 for AP, 0.4 for rendered previews, NMS IoU 0.7. Unit tests cover
coordinate inversion, padding-only detections and category mapping.

## Recorded results

Same frozen evaluation100 images and labels as the laptop RF-DETR run:

| Measurement | YOLOv8n on Pi + Hailo-8 |
|---|---:|
| Image count | 100 |
| AP@[.50:.95] | 0.44023 |
| AP50 | 0.60566 |
| AP75 | 0.47434 |
| Mean preprocessing | 2.99 ms |
| Mean infer API | 7.55 ms |
| Mean box conversion | 2.27 ms |
| Mean total | 12.81 ms |
| Median total | 11.88 ms |
| p95 total | 19.62 ms |

Sequential batch1 with two excluded warmup calls. Total starts at an already
decoded RGB image and excludes disk IO, rendering/saving and model loading.
Infer API includes HailoRT, PCIe and NMS; it is **not pure NPU execution time**.
Pi temperature was 44.4–45.5 C; throttle flags remained `0x0`.

This is a 100-image development subset, not the full COCO benchmark. Comparing
this time to RF-DETR Nano on a laptop changes model, resolution, precision,
hardware and software; do not report the ratio as a controlled accelerator speedup.
No power measurements, RF-DETR HEF compilation or RF-DETR split execution were done.
Manifest file SHA-256 differs from the earlier Windows report because Git converts
metadata line endings (CRLF versus LF). The Pi's hash matches the Git LF blob;
all 100 image IDs match and each JPEG plus subset ground truth passed its recorded hash.

Local generated files are in `artifacts/yolov8n-hailo8/`. The frozen shared result
is in `experiments/yolov8n-hailo8/`: COCO predictions, per-image timings, summary,
100 annotated images, contact sheet and setup/device evidence. New experiments
should use another `--output-dir` and leave this shared snapshot unchanged.

## Next project tasks

1. Establish RF-DETR float ONNX validation (the known third-image mismatch remains open).
2. Obtain Hailo Dataflow Compiler access on a supported x86_64 Linux host. The Pi
   runs HEFs with HailoRT; installing hailo-all does not install the compiler.
3. Audit the RF-DETR graph against that compiler, try parsing, and record actual
   unsupported subgraphs/errors. Choose a complete NPU/CPU boundary from evidence.
4. Validate full versus split outputs, then measure end-to-end transfers, accuracy,
   latency and power on this device. A reproducible compilation failure is also evidence.

Primary references: [Raspberry Pi AI setup](https://www.raspberrypi.com/documentation/computers/ai.html),
[official Hailo applications](https://github.com/hailo-ai/hailo-apps),
[Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo/tree/v2.16).

## Distribution dependency metadata caveat

`pip check` in this `--system-site-packages` environment is not clean: the
APT-provided hailort 4.23.0 metadata declares NumPy<2 and contextlib2/future,
while Raspberry Pi OS supplies NumPy 2.2.4 and omits those two Python packages.
It also reports unrelated APT tooling/type-stub dependencies. Real 100-image
inference and the post-reboot smoke test succeeded with the recorded environment.
We have not resolved the metadata discrepancy or claimed compatibility beyond
these tested runs. Do not blindly downgrade the system NumPy; preserve this
environment until a separately isolated replacement has passed the same checks.

Follow-up on6 December: [RF-DETR ONNX diagnosis and real float split](rfdetr-onnx-and-split.md). The previous raw mismatch is now diagnosed for the third image; task-level AP and split parity have been measured separately. DFC access is still pending.

Follow-up: DFC has now been obtained and a real Hailo/CPU prototype tested. See [DFC and hardware results](dfc-and-hybrid.md); earlier compiler-access blockers describe the previous stage.

For the completed same200-image baseline and full reproduction, see `yolo-holdout-comparison.md`. YOLO workloads now require the guard by default; use fresh output directories to preserve evidence.
