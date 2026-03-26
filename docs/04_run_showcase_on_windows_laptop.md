# 04 - Run Showcase On Windows Laptop

Use this guide for the final college presentation.

## Goal

Run a reliable live demo with fallback options even if webcam or hall setup fails.

## Step 1: Setup

Open PowerShell in project folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-lock.txt
git lfs pull
```

## Step 2: Run Preflight

```powershell
python scripts/release_preflight.py --profile showcase
```

Fix any FAIL before exam day.

## Step 3: Primary Demo (Webcam)

```powershell
python run_live.py --model-path artifacts/releases/deep_cnn_lstm_best_v1.0.0_fp16.ts --camera-index 0 --show-fps
```

Controls:
- q: quit
- c: clear subtitles

## Step 4: Fallback Demo (No Webcam)

If webcam permission or driver fails, run with video file:

```powershell
python run_live.py --model-path artifacts/releases/deep_cnn_lstm_best_v1.0.0_fp16.ts --input-video "Data/ISL_CSLRT_Corpus/Videos_Sentence_Level/let him take time/time (4).MP4" --max-frames 240
```

## Step 5: Emergency Fallback (No Model)

If model path is broken, you can still show pipeline behavior:

```powershell
python run_live.py
```

This uses fallback demo mode.

## Exam Day Checklist

Run this one day before:

```powershell
python scripts/release_preflight.py --profile showcase
python evaluate_project.py --checkpoint artifacts/releases/deep_cnn_lstm_best_v1.0.0.pt --split-mode random --seed 42 --report-tag pre_exam_check
python run_live.py --model-path artifacts/releases/deep_cnn_lstm_best_v1.0.0_fp16.ts --input-video "Data/ISL_CSLRT_Corpus/Videos_Sentence_Level/let him take time/time (4).MP4" --max-frames 60
```

Bring these backups on USB:
- final release assets
- one known-working sample video
- screenshot of metrics.json
