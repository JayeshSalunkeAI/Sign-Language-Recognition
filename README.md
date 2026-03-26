# Sign Language Recognition (Deep Learning + Live Subtitles)

This project is a final-year ready system for live sign language sentence recognition.

It runs locally, reads webcam feed, draws hand bounding boxes for explainability, and displays sentence subtitles in real time.

## Shipping-Ready Workflow (GitHub-Only Transfer)

This repository is now structured for three-machine collaboration:

1. High-end PC: training and final artifact generation.
2. Office low-end PC: quick verification and report checks.
3. Personal Windows laptop: final live showcase.

Use these step-by-step guides:

- `docs/01_setup_all_machines.md`
- `docs/02_train_on_high_end_pc.md`
- `docs/03_publish_release_and_transfer.md`
- `docs/04_run_showcase_on_windows_laptop.md`
- `docs/05_troubleshooting.md`

Key transfer policy:

- Code and configs use normal git.
- Final model artifacts are tracked with Git LFS under `artifacts/releases/`.
- Full dataset is shared as GitHub Release assets (split archives + checksums), not committed to git history.

## Implemented System

1. Deep training pipeline on ISL-CSLTR sentence-level frame sequences.
2. CNN-LSTM classifier for temporal sign sentence recognition.
3. Live subtitle app with:
	 - webcam feed,
	 - hand overlays,
	 - streaming prediction confidence,
	 - subtitle sentence builder with temporal smoothing.

## Dataset Assumed Structure

The current code is adapted to your local dataset layout:

```text
Data/
	ISL_CSLRT_Corpus/
		Frames_Sentence_Level/
			<sentence_text>/
				<signer_id>/
					frame_01.jpg
					frame_02.jpg
					...
```

Example path:

`Data/ISL_CSLRT_Corpus/Frames_Sentence_Level/you are welcome/7/*.jpg`

## Project Layout

- `train_deep_model.py`: train deep CNN-LSTM model.
- `run_live.py`: run webcam live subtitle app.
- `src/train/deep_dataset.py`: sequence dataset parsing and split logic.
- `src/models/cnn_lstm.py`: deep model definition.
- `src/train/train_deep_cnn.py`: full deep training loop.
- `src/inference/deep_sequence_predictor.py`: deep checkpoint runtime predictor.
- `src/app/live_subtitle_app.py`: live UI + inference + subtitle logic.
- `src/vision/hand_detector.py`: hand detection + bounding boxes.
- `src/inference/subtitle_buffer.py`: temporal voting and subtitle commit logic.

## Setup

Use Python 3.11.x for reliable MediaPipe behavior. A recommended version is stored in `.python-version`.

Install Git LFS once:

```bash
git lfs install
```

Create environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

Fallback if a pinned wheel is unavailable on your platform:

```bash
pip install -r requirements.txt
```

Pull LFS-tracked final artifacts:

```bash
git lfs pull
```

Run setup validation:

```bash
python scripts/release_preflight.py --profile showcase
```

## Quick Dataset Inspection

```bash
python -m src.train.inspect_data --frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level
```

This prints class count, signer count, and sequence frame statistics.

## Train Deep Model

Signer-aware split is the recommended default for stronger academic evaluation.

```bash
python train_deep_model.py \
	--frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level \
	--split-mode signer \
	--val-signer 7 \
	--test-signer 6 \
	--epochs 20 \
	--batch-size 8
```

Outputs:

- `artifacts/deep/deep_cnn_lstm_best.pt`
- `artifacts/deep/train_history.json`

## Run Live Subtitle Demo

```bash
python run_live.py --model-path artifacts/deep/deep_cnn_lstm_best.pt --camera-index 0
```

### Run Without Webcam (Offline Test Mode)

Use a prerecorded video and run headless:

```bash
python run_live.py \
	--model-path artifacts/deep/deep_cnn_lstm_best.pt \
	--input-video "Data/ISL_CSLRT_Corpus/Videos_Sentence_Level/let him take time/time (4).MP4" \
	--headless \
	--max-frames 120
```

## Environment Note (MediaPipe on Python 3.13)

In this environment, `mediapipe==0.10.33` does not expose the legacy `solutions` API,
so hand landmark-based bounding boxes are disabled automatically to avoid crashes.

Deep model inference, subtitle generation, and offline testing still work.

For full landmark overlays in live demo, use a Python environment where MediaPipe
`solutions.hands` is available (commonly Python 3.10/3.11 with compatible wheel).

Controls:

- `q`: quit
- `c`: clear subtitle and sequence buffers

## Notes On Model Modes

- If `.pt` checkpoint is provided: deep CNN-LSTM mode.
- If `.joblib` model is provided: classic feature baseline mode.
- If model file is missing: fallback demo mode.

## Final-Year Evaluation Checklist

1. Report signer-aware performance (preferred) and random split performance.
2. Include Top-1 accuracy and Macro-F1.
3. Include confusion matrix for common sentence confusions.
4. Include live demo FPS and latency.

## Reproducible Evaluation Commands

Run signer-aware evaluation:

```bash
python evaluate_project.py \
	--checkpoint artifacts/deep/deep_cnn_lstm_best.pt \
	--frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level \
	--split-mode signer \
	--val-signer 7 \
	--test-signer 6 \
	--output-dir results/eval \
	--report-tag signer
```

Run random-split evaluation:

```bash
python evaluate_project.py \
	--checkpoint artifacts/deep/deep_cnn_lstm_best.pt \
	--frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level \
	--split-mode random \
	--seed 42 \
	--val-ratio 0.15 \
	--test-ratio 0.15 \
	--output-dir results/eval \
	--report-tag random
```

Benchmark live inference FPS and latency (without webcam):

```bash
python benchmark_live_demo.py \
	--checkpoint artifacts/deep/deep_cnn_lstm_best.pt \
	--input-video "Data/ISL_CSLRT_Corpus/Videos_Sentence_Level/let him take time/time (4).MP4" \
	--max-frames 180 \
	--warmup-frames 20 \
	--output results/live_benchmark.json
```

Generated artifacts:

- `results/eval/<tag>/metrics.json`
- `results/eval/<tag>/confusion_matrix.npy`
- `results/eval/<tag>/labels.json`
- `results/eval/<tag>/confusion_matrix_top_classes.png`
- `results/live_benchmark.json`

## Suggested Next Upgrades

1. Replace ResNet18 backbone with stronger temporal backbone (VideoMAE/TimeSformer).
2. Add CTC-based gloss decoding for stronger continuous sequence modeling.
3. Add model quantization for faster CPU-only presentation.

## Implemented Upgrade Paths

### 1) Stronger Temporal Backbone (TimeSformer-style temporal modeling)

`train_deep_model.py` now supports a temporal transformer model (`--model-type temporal-transformer`) that uses temporal self-attention over frame features.

```bash
python train_deep_model.py \
	--frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level \
	--model-type temporal-transformer \
	--transformer-layers 2 \
	--transformer-heads 4 \
	--epochs 20 \
	--batch-size 8
```

### 2) CTC-based Gloss Decoding Baseline

A CTC training pipeline is added as a baseline in `train_ctc_gloss.py`.

```bash
python train_ctc_gloss.py \
	--frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level \
	--split-mode signer \
	--val-signer 7 \
	--test-signer 6 \
	--epochs 10 \
	--batch-size 6
```

Outputs:

- `artifacts/ctc/ctc_gloss_best.pt`
- `artifacts/ctc/ctc_history.json`

Note: This dataset release is sentence-level; the CTC baseline uses weak token targets derived from sentence text. For stronger gloss-level decoding, use explicit gloss-aligned annotations.

### 3) CPU-friendly Optimized Export (Quantization Fallback)

On some CPUs/PyTorch builds, dynamic int8 quantization kernels may be unavailable. A robust optimized export path is provided via `quantize_model.py` using TorchScript fp16/fp32 optimization.

```bash
python quantize_model.py \
	--checkpoint artifacts/deep/deep_cnn_lstm_best.pt \
	--mode fp16 \
	--optimize \
	--output-model artifacts/deep/deep_model_fp16.ts \
	--output-meta artifacts/deep/deep_model_fp16.meta.json
```

Run with exported model:

```bash
python run_live.py \
	--model-path artifacts/deep/deep_model_fp16.ts \
	--input-video "Data/ISL_CSLRT_Corpus/Videos_Sentence_Level/let him take time/time (4).MP4" \
	--headless \
	--max-frames 120
```
