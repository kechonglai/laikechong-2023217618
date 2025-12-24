import os

import cv2
import numpy as np


def load_image(image_path: str):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    return img_bgr


def region_of_interest(image: np.ndarray) -> np.ndarray:
    """简单取图像下方中间区域作为感兴趣区域（ROI）。"""
    height, width = image.shape[:2]

    # 创建与输入图像大小相同的全黑 mask
    if image.ndim == 2:
        mask = np.zeros_like(image)
        mask_color = 255
    else:
        mask = np.zeros_like(image)
        mask_color = (255, 255, 255)

    # 四边形区域：下方一块梯形区域
    polygon = np.array([
        [
            (0, height),
            (width, height),
            (int(0.6 * width), int(0.6 * height)),
            (int(0.4 * width), int(0.6 * height)),
        ]
    ], dtype=np.int32)

    cv2.fillPoly(mask, polygon, mask_color)
    roi = cv2.bitwise_and(image, mask)
    return roi


def detect_lanes(image_bgr: np.ndarray):
    # 1. 转灰度
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 2. 高斯模糊降噪
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Canny 边缘检测
    edges = cv2.Canny(blur, 50, 150)

    # 4. 只保留下方面路区域
    edges_roi = region_of_interest(edges)

    # 5. 使用概率霍夫变换检测直线
    lines = cv2.HoughLinesP(
        edges_roi,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=40,
        maxLineGap=100,
    )

    # 6. 在一张空白图上画出检测到的车道线
    line_image = np.zeros_like(image_bgr)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)

    # 7. 将车道线叠加回原始图像
    result = cv2.addWeighted(image_bgr, 0.8, line_image, 1.0, 0)

    return edges, edges_roi, result


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(base_dir, "exp2.jpg")
    results_dir = os.path.join(base_dir, "results_exp2")
    os.makedirs(results_dir, exist_ok=True)

    image_bgr = load_image(image_path)

    edges, edges_roi, result = detect_lanes(image_bgr)

    cv2.imwrite(os.path.join(results_dir, "edges.png"), edges)
    cv2.imwrite(os.path.join(results_dir, "edges_roi.png"), edges_roi)
    cv2.imwrite(os.path.join(results_dir, "lane_detected.png"), result)


if __name__ == "__main__":
    main()
