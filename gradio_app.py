from ultralytics import YOLO
from PIL import Image
import numpy as np
import gradio as gr

MODEL_PATH = r"models\yolo_waste_small\weights\best.pt"
model = YOLO(MODEL_PATH)

def detect(image: Image.Image):
    img = image.convert("RGB")
    results = model.predict(source=np.array(img), verbose=False)
    r0 = results[0]

    # Annotated image (boxes only, no text labels).
    annotated_bgr = r0.plot(labels=False, conf=False)
    annotated_rgb = annotated_bgr[..., ::-1]
    annotated_img = Image.fromarray(annotated_rgb)

    # Per-class summary: count + best confidence.
    per_class = {}
    detections_rows = []
    status = "Detections computed."
    if r0.boxes is not None and len(r0.boxes) > 0:
        xyxy = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        clss = r0.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), score, cls_id in zip(xyxy, confs, clss):
            name = model.names.get(int(cls_id), str(int(cls_id)))

            if name not in per_class:
                per_class[name] = {"count": 0, "best": 0.0}
            per_class[name]["count"] += 1
            per_class[name]["best"] = max(per_class[name]["best"], float(score))

            detections_rows.append([
                name,
                round(float(score) * 100, 2),
                round(float(x1), 1),
                round(float(y1), 1),
                round(float(x2), 1),
                round(float(y2), 1),
            ])
    else:
        status = "No detections. Try a different image."

    summary_rows = [
        [name, per_class[name]["count"], round(per_class[name]["best"] * 100, 2)]
        for name in sorted(per_class.keys(), key=lambda n: per_class[n]["best"], reverse=True)
    ]

    return img, annotated_img, status, summary_rows, detections_rows

demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="pil", label="Upload image"),  # ✅ slider removed
    ],
    outputs=[
        gr.Image(type="pil", label="Uploaded image"),
        gr.Image(type="pil", label="Detections (with boxes)"),
        gr.Markdown(label="Status"),
        gr.Dataframe(headers=["Class", "Count", "Best confidence (%)"], value=[], label="Summary"),
        gr.Dataframe(headers=["Class", "Confidence (%)", "x1", "y1", "x2", "y2"], value=[], label="All detections"),
    ],
    title="Déchets detector (YOLOv8)",
)

if __name__ == "__main__":
    demo.launch()