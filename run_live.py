import argparse
from pathlib import Path

from src.app.live_subtitle_app import LiveSubtitleApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run live sign subtitle demo")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/deep/deep_cnn_lstm_best.pt"),
        help="Path to deep checkpoint (.pt) or classic model (.joblib)",
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument(
        "--input-video",
        type=Path,
        default=None,
        help="Optional video file path for webcam-free testing/demo",
    )
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--hide-fps", action="store_true")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without cv2.imshow (useful on servers/no-display environments)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 means run until stream ends)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = LiveSubtitleApp(
        model_path=args.model_path,
        camera_index=args.camera_index,
        input_video_path=args.input_video,
        window_size=args.window_size,
        show_fps=not args.hide_fps,
        show_window=not args.headless,
        max_frames=args.max_frames,
    )
    app.run()


if __name__ == "__main__":
    main()
