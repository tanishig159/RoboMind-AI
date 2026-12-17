"""Phase 4: Camera-based RGB visual perception for RoboMind AI.

Captures RGB images from the MuJoCo `workspace_overview` camera using
`mujoco.Renderer` and detects the red, blue, and green cubes strictly from
image pixels via lightweight CPU OpenCV HSV color segmentation.

Limitation:
    Detections are reported in 2D image pixel coordinates (bounding box and
    pixel centroid). 3D world-coordinate estimation (via depth or camera
    extrinsics/homography) is not yet implemented in this module.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from robot_simulation import build_model

DEFAULT_CAMERA_NAME = "workspace_overview"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "perception"

# HSV thresholds in OpenCV scale: H in [0, 180], S in [0, 255], V in [0, 255].
# Red wraps around H=0/180, so two hue ranges are combined.
# Blue starts at H=100 to separate the royal-blue cube from Panda's cyan accents.
COLOR_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [
        ((0, 70, 35), (10, 255, 255)),
        ((170, 70, 35), (180, 255, 255)),
    ],
    "blue": [
        ((100, 70, 35), (130, 255, 255)),
    ],
    "green": [
        ((38, 65, 35), (85, 255, 255)),
    ],
}

# BGR colors used when annotating images (converted cleanly via RGB->BGR before imwrite)
LABEL_RGB_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (235, 60, 60),
    "blue": (60, 120, 245),
    "green": (50, 205, 90),
}


@dataclass(frozen=True)
class CubeDetection:
    """Visual detection of a single colored cube in 2D image pixel space."""

    color: str
    label: str
    bbox: tuple[int, int, int, int]  # (x, y, width, height) in pixels
    centroid: tuple[float, float]  # (cx, cy) in pixels
    area_px: float
    confidence: float  # Heuristic detection-quality score in [0.0, 1.0]


def capture_rgb(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    camera_name: str = DEFAULT_CAMERA_NAME,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> np.ndarray:
    """Render an RGB uint8 image (H, W, 3) from a MuJoCo camera."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model.")

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=camera_name)
        rgb = renderer.render().copy()
    finally:
        renderer.close()
    return rgb


def _compute_detection_confidence(
    hsv_image: np.ndarray,
    contour_mask: np.ndarray,
    contour_area: float,
    hull_area: float,
    expected_min_area: float,
) -> float:
    """Compute a documented heuristic detection-quality score in [0.0, 1.0].

    Combines three normalized terms:
      - color_strength (0.45): mean saturation & value inside the segmented mask
      - solidity       (0.30): contour_area / convex_hull_area (compactness)
      - size_score     (0.25): min(1.0, contour_area / (3.0 * expected_min_area))
    """
    sat_vals = hsv_image[:, :, 1][contour_mask > 0]
    val_vals = hsv_image[:, :, 2][contour_mask > 0]
    if sat_vals.size == 0:
        return 0.0

    sat_norm = float(np.clip(np.mean(sat_vals) / 200.0, 0.0, 1.0))
    val_norm = float(np.clip(np.mean(val_vals) / 180.0, 0.0, 1.0))
    color_strength = 0.65 * sat_norm + 0.35 * val_norm

    solidity = float(np.clip(contour_area / max(hull_area, 1e-6), 0.0, 1.0))
    size_score = float(np.clip(contour_area / max(3.0 * expected_min_area, 1.0), 0.0, 1.0))

    score = 0.45 * color_strength + 0.30 * solidity + 0.25 * size_score
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def detect_cubes(
    rgb_image: np.ndarray,
    *,
    min_area: float | None = None,
    max_area: float | None = None,
) -> list[CubeDetection]:
    """Detect red, blue, and green cubes from an RGB image using OpenCV HSV masks."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb_image.shape}.")

    height, width = rgb_image.shape[:2]
    scale = (width * height) / float(DEFAULT_WIDTH * DEFAULT_HEIGHT)
    min_contour_area = (75.0 * scale) if min_area is None else min_area
    max_contour_area = (12000.0 * scale) if max_area is None else max_area

    blurred = cv2.GaussianBlur(rgb_image, (3, 3), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
    kernel = np.ones((3, 3), dtype=np.uint8)

    detections: list[CubeDetection] = []
    for color_name, ranges in COLOR_HSV_RANGES.items():
        mask = np.zeros((height, width), dtype=np.uint8)
        for lower, upper in ranges:
            mask |= cv2.inRange(
                hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8),
            )

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_contour_area or area > max_contour_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / max(float(h), 1.0)
            if aspect_ratio < 0.4 or aspect_ratio > 2.5:
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            if hull_area <= 0.0 or (area / hull_area) < 0.65:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            else:
                cx = x + 0.5 * w
                cy = y + 0.5 * h

            contour_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness=cv2.FILLED)
            confidence = _compute_detection_confidence(
                hsv, contour_mask, area, hull_area, min_contour_area
            )

            detections.append(
                CubeDetection(
                    color=color_name,
                    label=f"{color_name}_cube",
                    bbox=(int(x), int(y), int(w), int(h)),
                    centroid=(round(cx, 2), round(cy, 2)),
                    area_px=round(area, 1),
                    confidence=confidence,
                )
            )

    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def annotate_detections(rgb_image: np.ndarray, detections: list[CubeDetection]) -> np.ndarray:
    """Draw bounding boxes, class labels, confidence scores, and centroids on an RGB image."""
    annotated = rgb_image.copy()
    height, width = annotated.shape[:2]
    placed_label_boxes: list[tuple[int, int, int, int]] = []

    for det in detections:
        x, y, w, h = det.bbox
        cx, cy = int(round(det.centroid[0])), int(round(det.centroid[1]))
        color_rgb = LABEL_RGB_COLORS.get(det.color, (255, 255, 255))

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color_rgb, 2)
        cv2.circle(annotated, (cx, cy), 4, (255, 255, 255), -1)
        cv2.circle(annotated, (cx, cy), 2, color_rgb, -1)

        text = f"{det.label} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        pad = 3
        box_w = tw + 2 * pad
        box_h = th + baseline + 2 * pad

        # Try placing label above bbox; flip below if out of top edge or overlapping another label.
        tx = min(max(0, x), max(0, width - box_w))
        ty_above = max(0, y - box_h - 2)
        ty_below = min(max(0, height - box_h), y + h + 2)
        candidate_rect = (tx, ty_above, tx + box_w, ty_above + box_h)

        overlaps = any(
            not (
                candidate_rect[2] <= prev[0]
                or candidate_rect[0] >= prev[2]
                or candidate_rect[3] <= prev[1]
                or candidate_rect[1] >= prev[3]
            )
            for prev in placed_label_boxes
        )
        if y - box_h - 2 < 0 or overlaps:
            tx1, ty1 = tx, ty_below
        else:
            tx1, ty1 = tx, ty_above

        tx2, ty2 = tx1 + box_w, ty1 + box_h
        placed_label_boxes.append((tx1, ty1, tx2, ty2))

        cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), (24, 24, 28), -1)
        cv2.putText(
            annotated,
            text,
            (tx1 + pad, ty2 - baseline - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color_rgb,
            1,
            cv2.LINE_AA,
        )

    return annotated


def save_annotated_image(annotated_rgb: np.ndarray, output_path: Path) -> Path:
    """Save an RGB image to disk using OpenCV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(output_path), bgr):
        raise OSError(f"Failed to write annotated image to {output_path}")
    return output_path


def run_perception_demo(
    *,
    camera_name: str = DEFAULT_CAMERA_NAME,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    output_path: Path = DEFAULT_OUTPUT_DIR / "scene_detection.png",
    show: bool = False,
) -> list[CubeDetection]:
    """Build the Phase 2 scene, settle physics, capture RGB, and detect cubes."""
    t_start = time.perf_counter()
    model, data = build_model()
    for _ in range(200):
        mujoco.mj_step(model, data)

    rgb = capture_rgb(model, data, camera_name=camera_name, width=width, height=height)
    detections = detect_cubes(rgb)
    annotated = annotate_detections(rgb, detections)
    saved_path = save_annotated_image(annotated, output_path)

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    print(f"Camera: {camera_name} ({width}x{height}) | Detections: {len(detections)} | Time: {elapsed_ms:.1f} ms")
    print("Note: Detections are in 2D pixel space only (3D world-coordinate estimation not yet implemented).")
    for det in detections:
        print(
            f"  - {det.label}: bbox={det.bbox}, centroid={det.centroid}, "
            f"area={det.area_px} px^2, confidence={det.confidence:.4f}"
        )
    print(f"Saved annotated image: {saved_path}")

    if show:
        cv2.imshow("RoboMind AI - Camera Perception", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RoboMind AI Phase 4 camera perception demo.")
    parser.add_argument("--camera", default=DEFAULT_CAMERA_NAME, help="MuJoCo camera name.")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Image width in pixels.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Image height in pixels.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "scene_detection.png",
        help="Path to save the annotated RGB image.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the annotated image in an OpenCV window until a key is pressed.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_perception_demo(
        camera_name=args.camera,
        width=args.width,
        height=args.height,
        output_path=args.output,
        show=args.show,
    )
