# 02 - Train And Finalize On High-End PC

Use this guide on your teammate's high-end machine.

## Goal

- Train final model
- Evaluate quality
- Export optimized model
- Generate benchmark report
- Prepare release artifacts

## Step 1: Confirm Dataset Location

Dataset must be extracted to:

Data/ISL_CSLRT_Corpus/Frames_Sentence_Level

Quick check:

```bash
python -m src.train.inspect_data --frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level
```

## Step 2: Train Deep Model

```bash
python train_deep_model.py \
  --frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level \
  --split-mode signer \
  --val-signer 7 \
  --test-signer 6 \
  --epochs 20 \
  --batch-size 8 \
  --model-type cnn-lstm
```

Expected output:
- artifacts/deep/deep_cnn_lstm_best.pt
- artifacts/deep/train_history.json

## Step 3: Evaluate Final Model

```bash
python evaluate_project.py \
  --checkpoint artifacts/deep/deep_cnn_lstm_best.pt \
  --frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level \
  --split-mode signer \
  --val-signer 7 \
  --test-signer 6 \
  --output-dir results/eval \
  --report-tag signer_final
```

Expected output:
- results/eval/signer_final/metrics.json
- results/eval/signer_final/confusion_matrix_top_classes.png

## Step 4: Export Optimized Model For Demo

```bash
python quantize_model.py \
  --checkpoint artifacts/deep/deep_cnn_lstm_best.pt \
  --mode fp16 \
  --optimize \
  --output-model artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.ts \
  --output-meta artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.meta.json
```

## Step 5: Run Benchmark

```bash
python benchmark_live_demo.py \
  --checkpoint artifacts/deep/deep_cnn_lstm_best.pt \
  --input-video "Data/ISL_CSLRT_Corpus/Videos_Sentence_Level/let him take time/time (4).MP4" \
  --max-frames 180 \
  --warmup-frames 20 \
  --output results/live_benchmark_final.json
```

## Step 6: Prepare Release Folder

Copy only final files to release folder:

```bash
mkdir -p artifacts/releases
cp artifacts/deep/deep_cnn_lstm_best.pt artifacts/releases/deep_cnn_lstm_best_v1.0.0.pt
cp artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.ts artifacts/releases/
cp artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.meta.json artifacts/releases/
cp artifacts/deep/train_history.json artifacts/releases/train_history_v1.0.0.json
```

Update artifacts/releases/release_manifest.json with correct file names and metrics path.

## Step 7: Commit, Tag, Push

```bash
git add artifacts/releases results/eval/signer_final results/live_benchmark_final.json
git commit -m "Release prep: v1.0.0 final model, metrics, and benchmark"
git tag -a v1.0.0-final -m "Final-year external showcase release"
git push origin main
git push origin v1.0.0-final
```

Then publish GitHub Release from tag and attach dataset packages (see docs/03_publish_release_and_transfer.md).
