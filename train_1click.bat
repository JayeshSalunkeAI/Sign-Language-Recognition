@echo off
title Train Deep Model
echo Starting Sign Language Model Training...
call .venv\Scripts\activate.bat

python train_deep_model.py --frames-root Data\ISL_CSLRT_Corpus\Frames_Sentence_Level --split-mode signer --val-signer 7 --test-signer 6 --epochs 20 --batch-size 8 --model-type cnn-lstm

echo Training complete. Optimizing model...
python quantize_model.py --checkpoint artifacts\deep\deep_cnn_lstm_best.pt --mode fp16 --optimize --output-model artifacts\deep\deep_cnn_lstm_best_v1.0.0_fp16.ts --output-meta artifacts\deep\deep_cnn_lstm_best_v1.0.0_fp16.meta.json

echo Packaging final release artifacts...
if not exist artifacts\releases mkdir artifacts\releases
copy /Y artifacts\deep\deep_cnn_lstm_best.pt artifacts\releases\deep_cnn_lstm_best_v1.0.0.pt
copy /Y artifacts\deep\deep_cnn_lstm_best_v1.0.0_fp16.ts artifacts\releases\
copy /Y artifacts\deep\deep_cnn_lstm_best_v1.0.0_fp16.meta.json artifacts\releases\
copy /Y artifacts\deep\train_history.json artifacts\releases\train_history_v1.0.0.json

echo Done! Release artifacts are ready for GitHub.
pause
