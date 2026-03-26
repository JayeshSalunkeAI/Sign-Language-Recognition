# 05 - Troubleshooting

## Python Version Error

Symptom:
- preflight says Python version not supported

Fix:
- use Python 3.11.x
- recreate virtual environment

## MediaPipe Hand Overlay Missing

Symptom:
- warning about mediapipe solutions API unavailable

Cause:
- usually Python 3.13 or incompatible wheel

Fix:
- switch to Python 3.11
- reinstall dependencies from requirements-lock.txt

## LFS Model Not Downloaded

Symptom:
- model file exists but tiny size or load fails

Fix:

```bash
git lfs install
git lfs pull
git lfs ls-files
```

## Dataset Not Found

Symptom:
- FileNotFoundError for Data/ISL_CSLRT_Corpus

Fix:
- download all dataset release parts
- verify checksum
- extract zip and place folder exactly at Data/ISL_CSLRT_Corpus

## Webcam Not Opening On Windows

Fixes:
- close Teams/Zoom/Meet if camera is already in use
- allow camera permissions in Windows settings
- try --camera-index 1
- use offline video fallback command from docs/04_run_showcase_on_windows_laptop.md

## Very Low FPS On Laptop

Fixes:
- use TorchScript fp16 model (.ts) instead of .pt
- reduce display load by running smaller input video
- close background apps

## Import Errors After Pull

Fix:

```bash
pip install --upgrade pip
pip install -r requirements-lock.txt
python -c "import torch, cv2, mediapipe, sklearn; print('ok')"
```

## Quick Support Command

Run preflight and paste full output to teammate:

```bash
python scripts/release_preflight.py --profile showcase
```
