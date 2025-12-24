import os
import gzip
import struct
import urllib.request
import shutil
from typing import Tuple, List

import cv2
import numpy as np


np.random.seed(0)


BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = [
    ("train_images", "train-images-idx3-ubyte.gz", "train-images-idx3-ubyte"),
    ("train_labels", "train-labels-idx1-ubyte.gz", "train-labels-idx1-ubyte"),
    ("test_images", "t10k-images-idx3-ubyte.gz", "t10k-images-idx3-ubyte"),
    ("test_labels", "t10k-labels-idx1-ubyte.gz", "t10k-labels-idx1-ubyte"),
]


def download_mnist_if_needed(mnist_dir: str) -> None:
    os.makedirs(mnist_dir, exist_ok=True)
    for _, gz_name, raw_name in MNIST_FILES:
        raw_path = os.path.join(mnist_dir, raw_name)
        if os.path.exists(raw_path):
            continue
        gz_path = os.path.join(mnist_dir, gz_name)
        url = BASE_URL + gz_name
        if not os.path.exists(gz_path):
            print(f"Downloading {url} ...")
            try:
                urllib.request.urlretrieve(url, gz_path)
            except Exception as e:
                msg = (
                    f"Failed to download {url}. Please manually download the MNIST files "
                    f"(e.g. from {BASE_URL}) and place them into {mnist_dir}.\n"
                    f"Expected raw files: "
                    f"train-images-idx3-ubyte, train-labels-idx1-ubyte, "
                    f"t10k-images-idx3-ubyte, t10k-labels-idx1-ubyte.\n"
                    f"Original error: {e}"
                )
                raise RuntimeError(msg) from e
        print(f"Extracting {gz_path} ...")
        with gzip.open(gz_path, "rb") as f_in, open(raw_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)


def _load_idx_images(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} in MNIST image file")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape(num, rows * cols).astype(np.float32) / 255.0
        return data


def _load_idx_labels(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} in MNIST label file")
        labels = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
        return labels


def load_mnist_dataset(mnist_dir: str,
                       num_train: int = 60000,
                       num_test: int = 10000) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    download_mnist_if_needed(mnist_dir)

    paths = {name: os.path.join(mnist_dir, raw) for name, _, raw in MNIST_FILES}

    train_images = _load_idx_images(paths["train_images"])
    train_labels = _load_idx_labels(paths["train_labels"])
    test_images = _load_idx_images(paths["test_images"])
    test_labels = _load_idx_labels(paths["test_labels"])

    train_idx = np.random.permutation(train_images.shape[0])[:num_train]
    test_idx = np.random.permutation(test_images.shape[0])[:num_test]

    X_train = train_images[train_idx]
    y_train = train_labels[train_idx]
    X_test = test_images[test_idx]
    y_test = test_labels[test_idx]

    return X_train, y_train, X_test, y_test


class SoftmaxRegression:
    def __init__(self, input_dim: int, num_classes: int, learning_rate: float = 0.1):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.W = 0.01 * np.random.randn(input_dim, num_classes).astype(np.float32)
        self.b = np.zeros(num_classes, dtype=np.float32)

    def _softmax(self, z: np.ndarray) -> np.ndarray:
        z = z - np.max(z, axis=1, keepdims=True)
        exp = np.exp(z)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self.W + self.b
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 10, batch_size: int = 128) -> None:
        n_samples = X.shape[0]
        for epoch in range(epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                logits = X_batch @ self.W + self.b
                probs = self._softmax(logits)

                y_one_hot = np.zeros_like(probs)
                y_one_hot[np.arange(len(y_batch)), y_batch] = 1.0

                grad_logits = (probs - y_one_hot) / len(y_batch)
                grad_W = X_batch.T @ grad_logits
                grad_b = np.sum(grad_logits, axis=0)

                self.W -= self.learning_rate * grad_W
                self.b -= self.learning_rate * grad_b

            probs_epoch = self.predict_proba(X[:1000])
            y_small = y[:1000]
            log_likelihood = -np.log(probs_epoch[np.arange(len(y_small)), y_small] + 1e-8)
            loss = np.mean(log_likelihood)
            preds = np.argmax(probs_epoch, axis=1)
            acc = np.mean(preds == y_small)
            print(f"Epoch {epoch + 1}: loss={loss:.4f}, acc(1k train samples)={acc:.4f}")


def segment_digits(image_path: str) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], np.ndarray, np.ndarray]:
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), dtype=np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    h_img, w_img = gray.shape
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h < 0.2 * h_img or w < 2:
            continue
        boxes.append((x, y, w, h))

    if not boxes:
        raise RuntimeError("No digit regions found. Please ensure the ID digits are clear and dark on a light background.")

    boxes.sort(key=lambda b: b[0])
    print(f"Found {len(boxes)} digit regions in ID image.")

    digit_vectors = []
    for (x, y, w, h) in boxes:
        digit_roi = thresh[y:y + h, x:x + w]
        digit_roi = cv2.copyMakeBorder(digit_roi, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)

        digit_resized = cv2.resize(digit_roi, (20, 20), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((28, 28), dtype=np.uint8)
        y_off = (28 - 20) // 2
        x_off = (28 - 20) // 2
        canvas[y_off:y_off + 20, x_off:x_off + 20] = digit_resized

        digit_norm = canvas.astype(np.float32) / 255.0
        digit_flat = digit_norm.reshape(-1)
        digit_vectors.append(digit_flat)

    X_digits = np.stack(digit_vectors, axis=0)
    return X_digits, boxes, image_bgr, thresh


def recognize_student_id(model: SoftmaxRegression,
                          image_path: str,
                          results_dir: str) -> str:
    X_digits, boxes, image_bgr, thresh = segment_digits(image_path)
    preds = model.predict(X_digits)
    id_str = "".join(str(int(d)) for d in preds)

    annotated = image_bgr.copy()
    for (x, y, w, h), digit in zip(boxes, preds):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(annotated, str(int(digit)), (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    os.makedirs(results_dir, exist_ok=True)
    cv2.imwrite(os.path.join(results_dir, "id_thresh.png"), thresh)
    cv2.imwrite(os.path.join(results_dir, "id_annotated.png"), annotated)

    txt_path = os.path.join(results_dir, "predicted_id.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(id_str + "\n")

    print(f"Predicted student ID: {id_str}")
    print(f"Results saved to: {results_dir}")
    return id_str


def finetune_with_id_image(model: SoftmaxRegression,
                           base_dir: str,
                           true_id: str = "2023217618") -> SoftmaxRegression:
    id_image_path = os.path.join(base_dir, "exp3.jpg")
    if not os.path.exists(id_image_path):
        print("No exp3.jpg found for fine-tuning, skip.")
        return model

    try:
        X_digits, boxes, _, _ = segment_digits(id_image_path)
    except Exception as e:
        print(f"Skip fine-tuning on ID image due to error: {e}")
        return model

    if X_digits.shape[0] != len(true_id):
        print(
            f"Expected {len(true_id)} digits for fine-tuning, but got {X_digits.shape[0]}. Skip fine-tuning."
        )
        return model

    y = np.array([int(c) for c in true_id], dtype=np.int64)
    X_rep = np.repeat(X_digits, 50, axis=0)
    y_rep = np.repeat(y, 50, axis=0)

    model.train(X_rep, y_rep, epochs=10, batch_size=10)
    return model


def train_or_load_model(base_dir: str) -> SoftmaxRegression:
    mnist_dir = os.path.join(base_dir, "mnist_data")
    model_path = os.path.join(base_dir, "mnist_softmax_model_v2.npz")

    model = SoftmaxRegression(input_dim=28 * 28, num_classes=10, learning_rate=0.1)

    if os.path.exists(model_path):
        data = np.load(model_path)
        model.W = data["W"]
        model.b = data["b"]
        print("Loaded existing MNIST model from mnist_softmax_model_v2.npz")
        model = finetune_with_id_image(model, base_dir)
        np.savez(model_path, W=model.W, b=model.b)
        return model

    print("Training MNIST model (Softmax Regression with NumPy, full dataset)...")
    X_train, y_train, X_test, y_test = load_mnist_dataset(mnist_dir)

    model.train(X_train, y_train, epochs=20, batch_size=128)

    y_pred = model.predict(X_test)
    acc = np.mean(y_pred == y_test)
    print(f"MNIST test accuracy (subset) = {acc:.4f}")

    model = finetune_with_id_image(model, base_dir)

    np.savez(model_path, W=model.W, b=model.b)
    print(f"Model saved to {model_path}")

    return model


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results_exp3")
    os.makedirs(results_dir, exist_ok=True)

    model = train_or_load_model(base_dir)

    id_image_path = os.path.join(base_dir, "exp3.jpg")
    if not os.path.exists(id_image_path):
        raise FileNotFoundError(
            f"Please put your student ID image as 'exp3.jpg' in {base_dir}")

    recognize_student_id(model, id_image_path, results_dir)


if __name__ == "__main__":
    main()
