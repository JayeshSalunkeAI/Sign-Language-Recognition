#!/bin/bash
echo "Starting Sign Language Model Training..."
source .venv/bin/activate

python train_deep_model.py --frames-root Data/ISL_CSLRT_Corpus/Frames_Sentence_Level --split-mode signer --val-signer 7 --test-signer 6 --epochs 20 --batch-size 8 --model-type cnn-lstm

echo "Training complete. Optimizing model..."
python quantize_model.py --checkpoint artifacts/deep/deep_cnn_lstm_best.pt --mode fp16 --optimize --output-model artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.ts --output-meta artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.meta.json

echo "Packaging final release artifacts..."
mkdir -p artifacts/releases
cp artifacts/deep/deep_cnn_lstm_best.pt artifacts/releases/deep_cnn_lstm_best_v1.0.0.pt
cp artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.ts artifacts/releases/
cp artifacts/deep/deep_cnn_lstm_best_v1.0.0_fp16.meta.json artifacts/releases/
cp artifacts/deep/train_history.json artifacts/releases/train_history_v1.0.0.json

echo "Done! Release artifacts are ready for GitHub."
read -p "Press Enter to exit..."
