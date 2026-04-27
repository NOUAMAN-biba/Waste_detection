from pathlib import Path

import cv2
from ultralytics import YOLO

# Edit these values if needed.
MODEL_PATH = Path("models/yolo_waste_small/weights/best.pt")
PREFERRED_WEBCAM_INDEX = 0
FALLBACK_WEBCAM_INDEXES = [0, 1, 2, 3]
CONF = 0.25
IMGSZ = 640
SAVE_DIR = Path("predictions")
DEVICE = None  # "cpu", "0", etc.


def pick_working_camera() -> int:
    for cam_index in [PREFERRED_WEBCAM_INDEX] + [
        idx for idx in FALLBACK_WEBCAM_INDEXES if idx != PREFERRED_WEBCAM_INDEX
    ]:
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue

        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None and frame.size > 0 and frame.mean() > 1:
            return cam_index

    raise RuntimeError(
        "Could not get a valid webcam frame. Close apps using camera, "
        "check Windows camera permission, then try again."
    )


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Update MODEL_PATH with your trained .pt path."
        )

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    webcam_index = pick_working_camera()

    print("Starting webcam detection...")
    print(f"Using webcam index: {webcam_index}")
    print("Press 'q' in the prediction window to stop.")

    # For webcam mode, Ultralytics returns a generator when stream=True.
    # We must iterate over it, otherwise nothing is displayed.
    stream_results = model.predict(
        source=webcam_index,
        conf=CONF,
        imgsz=IMGSZ,
        device=DEVICE,
        show=True,
        save=True,
        stream=True,
        project=str(SAVE_DIR),
        name="webcam",
        exist_ok=True,
        verbose=False,
    )
    for _ in stream_results:
        pass

    print(f"Saved webcam output to: {SAVE_DIR / 'webcam'}")


if __name__ == "__main__":
    main()
