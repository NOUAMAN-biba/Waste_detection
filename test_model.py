import argparse
from pathlib import Path

from ultralytics import YOLO

# Set your default values here to avoid passing args in terminal.
DEFAULT_MODEL_PATH = Path("models/yolo_waste_small/weights/best.pt")
DEFAULT_SOURCES = [
    "test1.jpg",
    # "dataset/test/images/example2.jpg",
]
DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 640
DEFAULT_SAVE_DIR = Path("predictions")
DEFAULT_DEVICE = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run predictions on images/files using a trained YOLO model."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to trained model weights (.pt).",
    )
    parser.add_argument(
        "--source",
        nargs="+",
        default=None,
        help="One or more image paths, a folder path, or a video path.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF,
        help="Confidence threshold for predictions.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help="Inference image size.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=DEFAULT_SAVE_DIR,
        help="Directory to save output images/video.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="Device to use, e.g. 'cpu', '0', '0,1'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_data = args.source if args.source else DEFAULT_SOURCES

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model file not found: {args.model}\n"
            "Update --model with your trained .pt path."
        )

    if not source_data:
        raise ValueError(
            "No source provided. Add image path(s) in DEFAULT_SOURCES "
            "or pass --source in terminal."
        )

    args.save_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))

    results = model.predict(
        source=source_data,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=str(args.save_dir),
        name="inference",
        exist_ok=True,
        verbose=False,
    )

    num_results = len(list(results))
    output_dir = args.save_dir / "inference"
    print(f"Done. Predicted {num_results} file(s).")
    print(f"Saved output images/video to: {output_dir}")


if __name__ == "__main__":
    main()
