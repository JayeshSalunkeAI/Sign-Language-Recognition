#!/bin/bash
echo "Running Preflight Checks..."
source .venv/bin/activate

python scripts/release_preflight.py --profile showcase

echo "Starting Live Subtitle Showcase..."
python run_live.py --model-path artifacts/releases/deep_cnn_lstm_best_v1.0.0_fp16.ts --camera-index 0 --show-fps

echo "Done!"
read -p "Press Enter to exit..."
