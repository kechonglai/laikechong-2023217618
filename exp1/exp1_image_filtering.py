import os

import cv2
import numpy as np
import matplotlib.pyplot as plt


def load_image(image_path: str):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return img_rgb, gray


def convolve2d(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kernel = kernel.astype(np.float32)
    kernel_flipped = np.flipud(np.fliplr(kernel))

    h, w = gray.shape
    kh, kw = kernel_flipped.shape
    pad_h = kh // 2
    pad_w = kw // 2

    padded = np.pad(gray.astype(np.float32),
                    ((pad_h, pad_h), (pad_w, pad_w)),
                    mode="constant",
                    constant_values=0)

    output = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + kh, j:j + kw]
            output[i, j] = np.sum(region * kernel_flipped)

    return output


SOBEL_X = np.array([[1, 0, -1],
                    [2, 0, -2],
                    [1, 0, -1]], dtype=np.float32)

SOBEL_Y = np.array([[1, 2, 1],
                    [0, 0, 0],
                    [-1, -2, -1]], dtype=np.float32)


GIVEN_KERNEL = np.array([[1, 0, -1],
                         [2, 0, -2],
                         [1, 0, -1]], dtype=np.float32)


def sobel_edge(gray: np.ndarray) -> np.ndarray:
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mag = mag / (mag.max() + 1e-6) * 255.0
    return mag.astype(np.uint8)


def apply_given_kernel(gray: np.ndarray) -> np.ndarray:
    filtered = convolve2d(gray, GIVEN_KERNEL)
    filtered = filtered - filtered.min()
    if filtered.max() > 0:
        filtered = filtered / filtered.max() * 255.0
    return filtered.astype(np.uint8)


def compute_color_histogram(rgb: np.ndarray, bins: int = 256) -> np.ndarray:
    hists = []
    for c in range(3):
        channel = rgb[:, :, c].astype(np.int32).ravel()
        hist = np.zeros(bins, dtype=np.int64)
        for value in channel:
            hist[value] += 1
        hists.append(hist)
    return np.stack(hists, axis=0)


def plot_color_histogram(histograms: np.ndarray, save_path: str):
    colors = ["r", "g", "b"]
    plt.figure()
    for i, color in enumerate(colors):
        plt.plot(histograms[i], color=color)
    plt.xlim([0, 255])
    plt.xlabel("Intensity")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def quantize_gray(gray: np.ndarray, levels: int = 8) -> np.ndarray:
    gray = gray.astype(np.float32)
    step = 256.0 / levels
    quantized = (gray / step).astype(np.int32)
    quantized[quantized >= levels] = levels - 1
    return quantized.astype(np.uint8)


def compute_glcm_features(gray: np.ndarray, levels: int = 8) -> np.ndarray:
    q = quantize_gray(gray, levels=levels)
    glcm = np.zeros((levels, levels), dtype=np.float64)

    h, w = q.shape
    for i in range(h):
        for j in range(w - 1):
            p = q[i, j]
            qv = q[i, j + 1]
            glcm[p, qv] += 1
            glcm[qv, p] += 1

    total = glcm.sum()
    if total == 0:
        return np.zeros(4, dtype=np.float64)

    glcm /= total

    contrast = 0.0
    energy = 0.0
    homogeneity = 0.0
    entropy = 0.0

    for i in range(levels):
        for j in range(levels):
            p = glcm[i, j]
            if p <= 0:
                continue
            contrast += (i - j) ** 2 * p
            energy += p ** 2
            homogeneity += p / (1.0 + abs(i - j))
            entropy -= p * np.log2(p)

    return np.array([contrast, energy, homogeneity, entropy], dtype=np.float64)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(base_dir, "exp1.jpg")
    results_dir = os.path.join(base_dir, "results_exp1")
    os.makedirs(results_dir, exist_ok=True)

    rgb, gray = load_image(image_path)

    sobel_mag = sobel_edge(gray)
    cv2.imwrite(os.path.join(results_dir, "sobel_edges.png"), sobel_mag)

    filtered_given = apply_given_kernel(gray)
    cv2.imwrite(os.path.join(results_dir, "given_kernel_filtered.png"), filtered_given)

    color_hist = compute_color_histogram(rgb, bins=256)
    np.save(os.path.join(results_dir, "color_hist.npy"), color_hist)
    plot_color_histogram(color_hist, os.path.join(results_dir, "color_hist.png"))

    texture_features = compute_glcm_features(gray, levels=8)
    np.save(os.path.join(results_dir, "texture_features.npy"), texture_features)


if __name__ == "__main__":
    main()
