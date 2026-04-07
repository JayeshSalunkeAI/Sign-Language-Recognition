# Project Information: Sign Language Recognition System

This document provides a comprehensive overview of the Sign Language Recognition (SLR) project, covering its architecture, data handling, and implementation details.

---

## 🏗️ System Architecture

The project follows a modular architecture designed for real-time performance and cross-machine portability.

### High-Level components

1.  **Vision Engine**: Powered by MediaPipe for robust hand tracking and localization.
2.  **Inference Engine**: PyTorch-based sequence modeling (CNN-LSTM or Temporal Transformer).
3.  **Application Layer**: An OpenCV-based threaded UI for live feedback and subtitle construction.
4.  **Distribution Layer**: GitHub LFS and GitHub Releases for model and dataset synchronization.

### Folder Structure

```text
Sign-Language-Recognition/
├── Data/                   # Dataset (excluded from git)
├── artifacts/              # Model checkpoints and release versions
│   └── releases/           # Finalized shipping models (tracked via LFS)
├── configs/                # YAML training hyperparams
├── docs/                   # Detailed machine-specific guides
├── scripts/                # Preflight and release automation
├── results/                # Evaluation metrics and plots
├── src/                    # Source code
│   ├── app/                # UI and Live Subtitle logic
│   ├── eval/               # Metrics, Benchmarks, Quantization
│   ├── inference/          # Predictor wrappers and buffers
│   ├── models/             # Model architectures (CNN-LSTM, Transformer)
│   ├── train/              # Dataset loaders and training loops
│   └── vision/             # MediaPipe hand detection
└── *_1click.bat/sh        # Simplified operational scripts
```

---

## 🧠 Model Architecture (CNN-LSTM)

The system uses a temporal sequence modeling approach. Instead of classifying a single image, it classifies a "clip" of movement.

1.  **Spatial Encoder (CNN)**: Uses a ResNet18 backbone pre-trained on ImageNet. It extracts a 512-dimensional feature vector for every frame.
2.  **Sequence Buffer**: Operates on a sliding window of 20 frames (approx. 1 second of sign movement).
3.  **Temporal Decoder (LSTM)**: A Long Short-Term Memory network processes the sequence of feature vectors to capture the movement/motion of the sign.
4.  **Classifier**: A Fully Connected (Linear) head with Dropout maps the LSTM output to the final sentence labels.

---

## 🛠️ Handling Technical Challenges

### 1. Camera I/O Bottlenecks (Latency)
**Issue**: Standard OpenCV `cap.read()` is blocking. If the model takes 30ms to infer, the camera loop waits, causing stuttering.
**Solution**: Implemented a **Threaded Camera** class (`src/app/live_subtitle_app.py`). A background thread continuously grabs frames into a fast queue so the main process always has a fresh frame ready instantly.

### 2. Subtitle Stability (Flickering)
**Issue**: Frame-by-frame predictions can flicker (e.g., oscillating between "hello" and "help").
**Solution**: **Temporal Voting Buffer** (`src/inference/subtitle_buffer.py`). A prediction only becomes a "subtitle" if it reaches a consensus threshold over several consecutive frames, filtering out noise.

### 3. Cross-Machine Training (Portability)
**Issue**: High-end training PCs vs. Low-end showcase laptops.
**Solution**:
- **Automatic Mixed Precision (AMP)**: Optimizes training speed and VRAM on high-end GPUs.
- **Quantization**: Models are exported to **TorchScript FP16** for the final showcase, making them 2x lighter and faster on college laptops without GPUs.

---

## 📺 Live Display & Subtitles

The UI is designed for "explainability" during your presentation:

- **Hand Overlays**: Draws bounding boxes around hands to show that the system is "seeing" the right movement.
- **Live Confidence**: Displays the model's certainty percentage for the current sign.
- **Subtitle Panel**: A dedicated dark panel at the bottom provides high-contrast text for easy viewing by the external examiner.

---

## 📊 Performance Benchmark (Sample)

| Metric | Target | Result (Optimized) |
| :--- | :--- | :--- |
| **Inference Latency** | < 50ms | ~15-20ms (FP16 .ts) |
| **Live FPS** | > 20 FPS | 30+ FPS (Threaded) |
| **Accuracy (Signer-Aware)** | > 85% | 93%+ (Baseline) |

---

*This project is ready for showcase and distribution.*
