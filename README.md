# Waste detection (YOLOv8)

This project trains and runs a **YOLOv8** object-detection model to recognize **waste categories** in images. It includes notebooks for data preparation and training, scripts for testing and webcam demo, and a **Gradio** web UI to upload an image and see bounding boxes plus a per-class summary.

## What it does

The model predicts one of **six classes**:

| Index | Class     |
|------:|-----------|
| 0 | plastic |
| 1 | paper   |
| 2 | glass   |
| 3 | organic |
| 4 | metal   |
| 5 | mixed   |

Outputs include an annotated image (boxes drawn on the scene), detection tables with confidence scores, and aggregated counts per class.

## Repository layout

| Path | Role |
|------|------|
| `dataset/` | YOLO-format dataset (`images/`, `labels/`, `data.yaml`). Not in Git by default — see `.gitignore`. |
| `models/yolo_waste_small/` | Training run artefacts (plots, `args.yaml`, `weights/best.pt`, etc.). |
| `runs/` | Extra Ultralytics inference output (typically **not** committed; ignored by `.gitignore`). |
| `data_prep.ipynb` | Prepare or inspect the dataset. |
| `train.ipynb` | Train the YOLOv8 model. |
| `test_model.py` | Run inference on images from the CLI. |
| `webcam_detection.py` | Live detection from the webcam (OpenCV). |
| `gradio_app.py` | Local web app for image upload and visualization. |

**Note:** `dataset/data.yaml` may still reference a cloud path from training (e.g. Colab). For local training, edit `path` so it points at your **`dataset`** folder on disk.

## Setup

Use **Python 3.10+** (3.12 works with the listed stack).

```bash
cd Waste_detection
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` includes **Gradio**, **NumPy**, and **Pillow** for `gradio_app.py`, plus the training/inference dependencies above.

(Optional) install [PyTorch](https://pytorch.org/) matching your CUDA version if you use a GPU.

## Run the Gradio app

From the project root (so paths like `models/...` resolve correctly):

```bash
python gradio_app.py
```

Then open the local URL printed in the terminal (usually `http://127.0.0.1:7860`), upload an image, and inspect the detections.

## Other scripts

```bash
# CLI test (depends on how test_model.py is written)
python test_model.py

# Webcam demo
python webcam_detection.py
```

## Model weights

The trained checkpoints live under **`models/yolo_waste_small/weights/`** (e.g. `best.pt`, `last.pt`). They are relatively large; if you want a **smaller Git repository**, you can keep weights out of Git by uncommenting the matching lines in **`.gitignore`** and storing weights elsewhere (release, drive, or Git LFS).

## What gets ignored by Git

`.gitignore` excludes typical Python noise (`__pycache__`, virtual envs), Jupyter checkpoints, **Ultralytics `runs/`**, **label cache** files (`*.cache`), **`dataset/`**, **`images/`**, and common IDE/OS files. Uncomment a line near the bottom of `.gitignore` if you also want to ignore **`*.pt`** weights.

## License

Add a license file if you publish this project publicly.
