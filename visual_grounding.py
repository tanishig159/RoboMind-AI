"""Phase 4.5: Camera calibration and 2D-to-3D visual grounding for RoboMind AI.

Converts 2D pixel detections from `perception.py` into 3D tabletop world
coordinates (X, Y, Z) using the MuJoCo camera's intrinsic parameters (`fovy`,
image resolution) and extrinsic pose (`cam_xpos`, `cam_xmat`), combined with
ray-plane intersection against the known tabletop object-center plane.

Note:
    Ground-truth cube positions from MuJoCo state are NEVER accessed here.
    All 3D estimates are derived strictly from pixel centroids, camera
    calibration, and the known tabletop/object geometry.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from perception import (
    DEFAULT_CAMERA_NAME,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    LABEL_RGB_COLORS,
    CubeDetection,
    capture_rgb,
    detect_cubes,
    save_annotated_image,
)
from robot_simulation import build_model

# Known physical scene constants from robot_simulation.py (never reading cube state)
TABLE_TOP_Z = 0.44
CUBE_HALF_HEIGHT = 0.025
DEFAULT_OBJECT_PLANE_Z = TABLE_TOP_Z + CUBE_HALF_HEIGHT  # 0.465 m cube-center height

DEFAULT_GROUNDING_OUTPUT = Path(__file__).resolve().parent / "outputs" / "grounding" / "grounded_scene.png"


@dataclass(frozen=True)
class CameraParameters:
    """Pinhole intrinsics and world extrinsics extracted from a MuJoCo camera."""

    camera_name: str
    width: int
    height: int
    fovy_deg: float
    fx: float
    fy: float
    cx: float
    cy: float
    intrinsic_matrix: np.ndarray  # (3, 3) K matrix
    cam_pos: np.ndarray  # (3,) world position C
    cam_rot: np.ndarray  # (3, 3) R_world_cam (columns: +X right, +Y up, +Z backward)


@dataclass(frozen=True)
class GroundedObject:
    """A 2D visual detection grounded to a 3D world position on the tabletop plane."""

    detection: CubeDetection
    world_pos: np.ndarray  # (X, Y, Z) in metres
    ray_origin: np.ndarray  # (3,) camera center in world coordinates
    ray_dir: np.ndarray  # (3,) unit world ray direction
    ray_distance_m: float  # Distance along ray from camera center to intersection


def extract_camera_parameters(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    camera_name: str = DEFAULT_CAMERA_NAME,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> CameraParameters:
    """Extract pinhole intrinsics and world extrinsics for a MuJoCo camera."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}.")

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model.")

    fovy_deg = float(model.cam_fovy[cam_id])
    if fovy_deg <= 0.0 or fovy_deg >= 180.0:
        raise ValueError(f"Invalid camera vertical FOV: {fovy_deg} deg.")

    # MuJoCo offscreen rendering uses square pixels derived from vertical FOV (fovy).
    # Pixel indices span [0, width-1] x [0, height-1], so principal point sits at ((W-1)/2, (H-1)/2).
    focal_px = 0.5 * height / math.tan(0.5 * math.radians(fovy_deg))
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)

    intrinsic_matrix = np.array(
        [
            [focal_px, 0.0, cx],
            [0.0, focal_px, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    mujoco.mj_kinematics(model, data)
    cam_pos = data.cam_xpos[cam_id].astype(np.float64, copy=True)
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3).astype(np.float64, copy=True)

    return CameraParameters(
        camera_name=camera_name,
        width=width,
        height=height,
        fovy_deg=fovy_deg,
        fx=focal_px,
        fy=focal_px,
        cx=cx,
        cy=cy,
        intrinsic_matrix=intrinsic_matrix,
        cam_pos=cam_pos,
        cam_rot=cam_rot,
    )


def pixel_to_world_ray(
    u: float,
    v: float,
    camera_params: CameraParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 2D image pixel coordinates (u, v) to a 3D world ray (origin, unit_dir)."""
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError(f"Pixel coordinates must be finite, got ({u}, {v}).")
    if u < -0.5 or u > camera_params.width - 0.5 or v < -0.5 or v > camera_params.height - 0.5:
        raise ValueError(
            f"Pixel ({u:.2f}, {v:.2f}) is outside image bounds "
            f"[0, {camera_params.width - 1}] x [0, {camera_params.height - 1}]."
        )

    # Image v increases downward, whereas MuJoCo camera +Y points upward and camera views along -Z.
    x_norm = (u - camera_params.cx) / camera_params.fx
    y_norm = (camera_params.cy - v) / camera_params.fy
    ray_cam = np.array([x_norm, y_norm, -1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)

    ray_world = camera_params.cam_rot @ ray_cam
    ray_world /= np.linalg.norm(ray_world)
    return camera_params.cam_pos.copy(), ray_world


def intersect_ray_with_plane(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    plane_point: np.ndarray,
    plane_normal: np.ndarray,
    *,
    parallel_eps: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Intersect a 3D ray with a plane defined by `(P - plane_point) . plane_normal = 0`."""
    normal_norm = float(np.linalg.norm(plane_normal))
    if normal_norm < 1e-12:
        raise ValueError("Plane normal vector cannot be zero.")
    unit_normal = plane_normal / normal_norm

    denom = float(np.dot(ray_dir, unit_normal))
    if abs(denom) < parallel_eps:
        raise ValueError(
            f"Camera ray is parallel or nearly parallel to target plane (dot={denom:.3e})."
        )

    t = float(np.dot(plane_point - ray_origin, unit_normal) / denom)
    if t <= 0.0:
        raise ValueError(
            f"Ray-plane intersection lies behind the camera (t={t:.4f} m <= 0)."
        )

    point_3d = ray_origin + t * ray_dir
    return point_3d, t


def pixel_to_tabletop_world(
    u: float,
    v: float,
    camera_params: CameraParameters,
    *,
    plane_z: float = DEFAULT_OBJECT_PLANE_Z,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Project a pixel (u, v) onto the horizontal plane z = plane_z."""
    ray_origin, ray_dir = pixel_to_world_ray(u, v, camera_params)
    plane_point = np.array([0.0, 0.0, plane_z], dtype=np.float64)
    plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    world_pos, ray_dist = intersect_ray_with_plane(ray_origin, ray_dir, plane_point, plane_normal)
    return world_pos, ray_dir, ray_dist


def ground_detections(
    detections: list[CubeDetection],
    camera_params: CameraParameters,
    *,
    plane_z: float = DEFAULT_OBJECT_PLANE_Z,
) -> list[GroundedObject]:
    """Estimate 3D world positions for each detected cube using its pixel centroid."""
    grounded: list[GroundedObject] = []
    for det in detections:
        u, v = det.centroid
        world_pos, ray_dir, ray_dist = pixel_to_tabletop_world(
            u, v, camera_params, plane_z=plane_z
        )
        grounded.append(
            GroundedObject(
                detection=det,
                world_pos=world_pos,
                ray_origin=camera_params.cam_pos.copy(),
                ray_dir=ray_dir,
                ray_distance_m=ray_dist,
            )
        )
    return grounded


def annotate_grounded_image(
    rgb_image: np.ndarray,
    grounded_objects: list[GroundedObject],
) -> np.ndarray:
    """Annotate an RGB image with bounding boxes, centroids, and estimated 3D coordinates."""
    annotated = rgb_image.copy()
    height, width = annotated.shape[:2]
    # Avoid overlapping previously placed labels OR any cube bounding box.
    occupied_rects: list[tuple[int, int, int, int]] = [
        (obj.detection.bbox[0], obj.detection.bbox[1], obj.detection.bbox[0] + obj.detection.bbox[2], obj.detection.bbox[1] + obj.detection.bbox[3])
        for obj in grounded_objects
    ]

    for obj in grounded_objects:
        det = obj.detection
        x, y, w, h = det.bbox
        cx, cy = int(round(det.centroid[0])), int(round(det.centroid[1]))
        color_rgb = LABEL_RGB_COLORS.get(det.color, (255, 255, 255))

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color_rgb, 2)
        cv2.circle(annotated, (cx, cy), 4, (255, 255, 255), -1)
        cv2.circle(annotated, (cx, cy), 2, color_rgb, -1)

        wx, wy, wz = obj.world_pos
        text = f"{det.label} ({wx:.3f}, {wy:.3f}, {wz:.3f})m"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
        pad = 3
        box_w = tw + 2 * pad
        box_h = th + baseline + 2 * pad

        tx_left = min(max(0, x), max(0, width - box_w))
        tx_shift_left = max(0, x + w - box_w)
        candidates = [
            (tx_left, y + h + 3),
            (tx_left, y - box_h - 3),
            (tx_shift_left, y - box_h - 3),
            (tx_shift_left, y + h + 3),
            (tx_left, y + h + box_h + 6),
            (tx_left, y - 2 * box_h - 6),
        ]
        chosen_pos = None
        for cx_cand, cy_cand in candidates:
            if cy_cand < 0 or cy_cand + box_h > height:
                continue
            rect = (cx_cand, cy_cand, cx_cand + box_w, cy_cand + box_h)
            overlaps = any(
                not (
                    rect[2] <= prev[0]
                    or rect[0] >= prev[2]
                    or rect[3] <= prev[1]
                    or rect[1] >= prev[3]
                )
                for prev in occupied_rects
            )
            if not overlaps:
                chosen_pos = (cx_cand, cy_cand)
                break

        tx, ty1 = chosen_pos if chosen_pos is not None else (tx_left, max(0, min(height - box_h, y + h + 3)))
        tx2, ty2 = tx + box_w, ty1 + box_h
        occupied_rects.append((tx, ty1, tx2, ty2))

        cv2.rectangle(annotated, (tx, ty1), (tx2, ty2), (24, 24, 28), -1)
        cv2.putText(
            annotated,
            text,
            (tx + pad, ty2 - baseline - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            color_rgb,
            1,
            cv2.LINE_AA,
        )

    return annotated


def run_grounding_demo(
    *,
    camera_name: str = DEFAULT_CAMERA_NAME,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    plane_z: float = DEFAULT_OBJECT_PLANE_Z,
    output_path: Path = DEFAULT_GROUNDING_OUTPUT,
) -> list[GroundedObject]:
    """Run camera capture, 2D cube detection, and 3D tabletop grounding."""
    t_start = time.perf_counter()
    model, data = build_model()
    for _ in range(200):
        mujoco.mj_step(model, data)

    cam_params = extract_camera_parameters(
        model, data, camera_name=camera_name, width=width, height=height
    )
    rgb = capture_rgb(model, data, camera_name=camera_name, width=width, height=height)
    detections = detect_cubes(rgb)
    grounded = ground_detections(detections, cam_params, plane_z=plane_z)

    annotated = annotate_grounded_image(rgb, grounded)
    saved_path = save_annotated_image(annotated, output_path)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    print(
        f"Camera: {cam_params.camera_name} ({width}x{height}, fovy={cam_params.fovy_deg:.1f} deg, "
        f"fx=fy={cam_params.fx:.2f} px) | Plane z={plane_z:.3f} m | Time: {elapsed_ms:.1f} ms"
    )
    print(f"Grounded objects: {len(grounded)}")
    for obj in grounded:
        wx, wy, wz = obj.world_pos
        print(
            f"  - {obj.detection.label}: pixel={obj.detection.centroid} -> "
            f"world=({wx:.4f}, {wy:.4f}, {wz:.4f}) m (conf={obj.detection.confidence:.4f})"
        )
    print(f"Saved annotated grounding image: {saved_path}")
    return grounded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RoboMind AI Phase 4.5 visual grounding demo.")
    parser.add_argument("--camera", default=DEFAULT_CAMERA_NAME, help="MuJoCo camera name.")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Image width in pixels.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Image height in pixels.")
    parser.add_argument(
        "--plane-z",
        type=float,
        default=DEFAULT_OBJECT_PLANE_Z,
        help="Horizontal plane height in world metres (default: tabletop + half cube = 0.465 m).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_GROUNDING_OUTPUT,
        help="Path to save the annotated visual grounding image.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_grounding_demo(
        camera_name=args.camera,
        width=args.width,
        height=args.height,
        plane_z=args.plane_z,
        output_path=args.output,
    )
