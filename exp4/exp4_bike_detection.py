import os
import urllib.request
from typing import List, Tuple

import cv2
import numpy as np


YOLO_CFG_URL = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"
YOLO_WEIGHTS_URL = "https://pjreddie.com/media/files/yolov3.weights"
COCO_NAMES_URL = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"


def download_file(url: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, dst_path)


def prepare_yolo_files(model_dir: str) -> Tuple[str, str, str]:
    os.makedirs(model_dir, exist_ok=True)
    cfg_path = os.path.join(model_dir, "yolov3.cfg")
    weights_path = os.path.join(model_dir, "yolov3.weights")
    names_path = os.path.join(model_dir, "coco.names")

    for url, path in [
        (YOLO_CFG_URL, cfg_path),
        (YOLO_WEIGHTS_URL, weights_path),
        (COCO_NAMES_URL, names_path),
    ]:
        if not os.path.exists(path):
            try:
                download_file(url, path)
            except Exception as e:
                msg = (
                    f"Failed to download {url}. Please download it manually and place it as {path}.\n"
                    f"Original error: {e}"
                )
                raise RuntimeError(msg) from e

    return cfg_path, weights_path, names_path


def load_class_names(names_path: str) -> List[str]:
    with open(names_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def load_yolo_model(model_dir: str):
    cfg_path, weights_path, names_path = prepare_yolo_files(model_dir)

    net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    layer_names = net.getLayerNames()
    out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

    class_names = load_class_names(names_path)

    return net, out_layers, class_names


def detect_bicycles(
    image_bgr: np.ndarray,
    net,
    out_layers: List[str],
    class_names: List[str],
    conf_thresh: float = 0.5,
    nms_thresh: float = 0.4,
):
    h, w = image_bgr.shape[:2]

    blob = cv2.dnn.blobFromImage(image_bgr, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    layer_outputs = net.forward(out_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if confidence < conf_thresh:
                continue

            class_name = class_names[class_id] if 0 <= class_id < len(class_names) else ""
            if class_name != "bicycle":
                continue

            center_x = int(detection[0] * w)
            center_y = int(detection[1] * h)
            bw = int(detection[2] * w)
            bh = int(detection[3] * h)
            x = int(center_x - bw / 2)
            y = int(center_y - bh / 2)

            boxes.append([x, y, bw, bh])
            confidences.append(confidence)
            class_ids.append(class_id)

    idxs = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, nms_thresh)

    annotated = image_bgr.copy()
    count = 0

    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, bw, bh = boxes[i]
            conf = confidences[i]
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            label = f"bicycle {conf:.2f}"
            cv2.putText(
                annotated,
                label,
                (x, max(y - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
            count += 1

    return annotated, count


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(base_dir, "exp4.jpg")
    results_dir = os.path.join(base_dir, "results_exp4")
    model_dir = os.path.join(base_dir, "models")

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Please put a campus shared-bicycle image as 'exp4.jpg' in {base_dir}"
        )

    os.makedirs(results_dir, exist_ok=True)

    net, out_layers, class_names = load_yolo_model(model_dir)

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    annotated, count = detect_bicycles(image_bgr, net, out_layers, class_names)

    out_image_path = os.path.join(results_dir, "bikes_detected.png")
    cv2.imwrite(out_image_path, annotated)

    count_path = os.path.join(results_dir, "bike_count.txt")
    with open(count_path, "w", encoding="utf-8") as f:
        f.write(str(count) + "\n")

    print(f"Detected {count} bicycles. Results saved to {results_dir}")


if __name__ == "__main__":
    main()
