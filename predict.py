# predict.py
from ultralytics import YOLO
import os
import cv2

FAULT_CLASSES = {"broken_disc", "pollution_flashover", "dirt", "flashover", "crack", "other"}
HEALTHY_LABELS = {"insulator"}

def norm(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")

def classify_image(result, min_conf=0.25):
    name_to_id = {norm(v): k for k, v in result.names.items()}

    fault_ids   = {i for n, i in name_to_id.items() if n in FAULT_CLASSES}
    healthy_ids = {i for n, i in name_to_id.items() if n in HEALTHY_LABELS}

    cls_ids  = result.boxes.cls.int().tolist() if result.boxes is not None else []
    confs    = result.boxes.conf.tolist() if result.boxes is not None else []
    kept     = [(cid, confs[i]) for i, cid in enumerate(cls_ids) if confs[i] >= min_conf]

    detected_names = [norm(result.names[int(cid)]) for cid, _ in kept]

    has_fault   = any(int(cid) in fault_ids for cid, _ in kept)
    only_healthy = len(kept) > 0 and all(int(cid) in healthy_ids for cid, _ in kept)

    if has_fault:
        status = "Unhealthy"
    elif only_healthy or len(kept) == 0:
        status = "Healthy"
    else:
        status = "Unhealthy"

    return status, detected_names

def overlay_status(img_path, status, save_path):
    img = cv2.imread(img_path)
    color = (0, 255, 0) if status == "Healthy" else (0, 0, 255)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2.0
    thickness = 4

    longest_text = "Status: Unhealthy"
    (text_w, text_h), _ = cv2.getTextSize(longest_text, font, font_scale, thickness)

    cv2.rectangle(img, (10, 10), (20 + text_w, 30 + text_h), (0, 0, 0), -1)

    text = f"Status: {status}"
    cv2.putText(img, text, (20, 20 + text_h), font, font_scale, color, thickness, cv2.LINE_AA)

    cv2.imwrite(save_path, img)

def run_prediction(img_path, model_path="D:/learn2/runs/detect/train/weights/best.pt", output_dir="static/outputs"):
    os.makedirs(output_dir, exist_ok=True)

    model = YOLO(model_path)
    results = model.predict(source=img_path, save=True, verbose=False)

    for r in results:
        status, detected = classify_image(r, min_conf=0.25)

        save_dir = results[0].save_dir
        yolo_out = os.path.join(save_dir, os.path.basename(img_path))
        final_out = os.path.join(output_dir, "status_" + os.path.basename(img_path))
        overlay_status(yolo_out, status, final_out)

        return status, detected, final_out
