import os
import cv2
import shutil
import numpy as np
from PIL import Image
import config

def compute_crack_severity(image_path):
    img = np.array(Image.open(image_path).convert('L'))

    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

    crack_pixel_ratio = np.sum(edges > 0) / edges.size

    mean_intensity = np.mean(edges[edges > 0]) if np.sum(edges > 0) > 0 else 0

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_contour_area = sum(cv2.contourArea(c) for c in contours) / edges.size if contours else 0

    severity_score = (crack_pixel_ratio * 0.5) + (total_contour_area * 0.4) + (mean_intensity / 255 * 0.1)
    return severity_score

def assign_severity(image_path, is_cracked):
    if not is_cracked:
        return 'no_crack'

    score = compute_crack_severity(image_path)

    if score < 0.1382:
        return 'minor_crack'
    elif score > 0.1692:
        return 'severe_crack'
    else:
        return 'moderate_crack'

def prepare_dataset(negative_dir, positive_dir):
    if os.path.exists(config.SEVERITY_DIR):
        shutil.rmtree(config.SEVERITY_DIR)

    for cls in config.SEVERITY_CLASSES.keys():
        os.makedirs(os.path.join(config.SEVERITY_DIR, cls), exist_ok=True)

    severity_counts = {cls: 0 for cls in config.SEVERITY_CLASSES.keys()}

    for img_file in os.listdir(negative_dir):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            src = os.path.join(negative_dir, img_file)
            dst = os.path.join(config.SEVERITY_DIR, 'no_crack', img_file)
            shutil.copy2(src, dst)
            severity_counts['no_crack'] += 1
    for img_file in os.listdir(positive_dir):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            src = os.path.join(positive_dir, img_file)
            severity = assign_severity(src, is_cracked=True)
            dst = os.path.join(config.SEVERITY_DIR, severity, img_file)
            shutil.copy2(src, dst)
            severity_counts[severity] += 1

    print("\nDataset distribution computed successfully:")
    for cls, count in severity_counts.items():
        print(f"  {cls}: {count} images")
    return severity_counts

if __name__ == "__main__":
    raw_neg = os.path.join(config.DATA_DIR, "Negative")
    raw_pos = os.path.join(config.DATA_DIR, "Positive")
    if os.path.exists(raw_neg) and os.path.exists(raw_pos):
        prepare_dataset(raw_neg, raw_pos)
    else:
        print("Raw source paths not found. Please review directories in config.py.")
