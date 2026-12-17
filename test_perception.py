"""Tests for Phase 4 camera-based RGB visual perception across poses and lighting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from perception import (
    DEFAULT_CAMERA_NAME,
    DEFAULT_HEIGHT,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WIDTH,
    CubeDetection,
    annotate_detections,
    capture_rgb,
    detect_cubes,
    save_annotated_image,
)
from robot_simulation import build_model

CUBE_BODY_TO_LABEL = {
    "cube_red": "red_cube",
    "cube_blue": "blue_cube",
    "cube_green": "green_cube",
}


@dataclass(frozen=True)
class PerceptionScenario:
    """Test scenario specifying cube placements and lighting scaling."""

    name: str
    cube_positions: dict[str, tuple[float, float, float]]
    diffuse_scale: float = 1.0
    ambient_scale: float = 1.0
    headlight_scale: float = 1.0
    light_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)


def project_world_to_pixel(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    world_pos: np.ndarray,
    camera_name: str = DEFAULT_CAMERA_NAME,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> tuple[float, float]:
    """Project a 3D world point to 2D pixel coordinates for test evaluation only."""
    cam_id = model.camera(camera_name).id
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    focal = 0.5 * height / math.tan(0.5 * fovy_rad)

    p_cam = cam_mat.T @ (world_pos - cam_pos)
    u = 0.5 * width + focal * (p_cam[0] / (-p_cam[2]))
    v = 0.5 * height - focal * (p_cam[1] / (-p_cam[2]))
    return float(u), float(v)


def set_cube_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cube_positions: dict[str, tuple[float, float, float]],
) -> None:
    """Place the three cubes at specified tabletop positions and settle physics."""
    for body_name, pos in cube_positions.items():
        joint_name = f"{body_name}_joint"
        j_id = model.joint(joint_name).id
        q_adr = model.jnt_qposadr[j_id]
        v_adr = model.jnt_dofadr[j_id]
        data.qpos[q_adr : q_adr + 3] = pos
        data.qpos[q_adr + 3 : q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[v_adr : v_adr + 6] = 0.0

    for _ in range(200):
        mujoco.mj_step(model, data)


def apply_lighting_variation(model: mujoco.MjModel, scenario: PerceptionScenario) -> None:
    """Adjust scene lighting parameters to test robustness under lighting changes."""
    tint = np.array(scenario.light_tint, dtype=np.float32)
    for i in range(model.nlight):
        model.light_diffuse[i] = np.clip(model.light_diffuse[i] * scenario.diffuse_scale * tint, 0.0, 1.0)
        model.light_ambient[i] = np.clip(model.light_ambient[i] * scenario.ambient_scale * tint, 0.0, 1.0)
    model.vis.headlight.ambient[:] = np.clip(
        model.vis.headlight.ambient * scenario.headlight_scale * tint, 0.0, 1.0
    )
    model.vis.headlight.diffuse[:] = np.clip(
        model.vis.headlight.diffuse * scenario.headlight_scale * tint, 0.0, 1.0
    )


def evaluate_scenario(scenario: PerceptionScenario, output_dir: Path) -> dict[str, object]:
    """Run perception on a scenario and compare pixel detections against projected truth."""
    model, data = build_model()
    apply_lighting_variation(model, scenario)
    set_cube_positions(model, data, scenario.cube_positions)

    rgb = capture_rgb(model, data)
    detections: list[CubeDetection] = detect_cubes(rgb)
    annotated = annotate_detections(rgb, detections)
    saved_path = save_annotated_image(annotated, output_dir / f"{scenario.name}.png")

    expected_labels = set(CUBE_BODY_TO_LABEL.values())
    by_label: dict[str, list[CubeDetection]] = {lbl: [] for lbl in expected_labels}
    unexpected_detections: list[CubeDetection] = []
    for det in detections:
        if det.label in by_label:
            by_label[det.label].append(det)
        else:
            unexpected_detections.append(det)

    false_positives = len(unexpected_detections)
    pixel_errors: dict[str, float] = {}
    detected_flags: dict[str, bool] = {}

    for body_name, label in CUBE_BODY_TO_LABEL.items():
        matches = by_label[label]
        if len(matches) > 1:
            false_positives += len(matches) - 1
        detected_flags[label] = len(matches) >= 1
        if matches:
            gt_u, gt_v = project_world_to_pixel(model, data, data.body(body_name).xpos)
            det_u, det_v = matches[0].centroid
            pixel_errors[label] = round(math.hypot(det_u - gt_u, det_v - gt_v), 2)

    all_detected = all(detected_flags.values())
    return {
        "scenario": scenario.name,
        "all_detected": all_detected,
        "detected": detected_flags,
        "false_positives": false_positives,
        "pixel_errors": pixel_errors,
        "confidences": {d.label: d.confidence for d in detections},
        "image_path": saved_path,
    }


def run_all_tests() -> bool:
    """Execute perception tests across cube arrangements and lighting conditions."""
    scenarios = [
        PerceptionScenario(
            name="01_default_scene",
            cube_positions={
                "cube_red": (0.14, -0.14, 0.465),
                "cube_blue": (0.20, 0.00, 0.465),
                "cube_green": (0.14, 0.14, 0.465),
            },
        ),
        PerceptionScenario(
            name="02_spread_positions",
            cube_positions={
                "cube_red": (0.05, 0.22, 0.465),
                "cube_blue": (0.34, -0.20, 0.465),
                "cube_green": (0.30, 0.18, 0.465),
            },
        ),
        PerceptionScenario(
            name="03_post_pick_place_pose",
            cube_positions={
                "cube_red": (0.26, 0.18, 0.465),
                "cube_blue": (0.12, -0.18, 0.465),
                "cube_green": (0.34, -0.02, 0.465),
            },
        ),
        PerceptionScenario(
            name="04_dim_lighting",
            cube_positions={
                "cube_red": (0.18, -0.16, 0.465),
                "cube_blue": (0.24, 0.02, 0.465),
                "cube_green": (0.16, 0.20, 0.465),
            },
            diffuse_scale=0.45,
            ambient_scale=0.50,
            headlight_scale=0.45,
        ),
        PerceptionScenario(
            name="05_bright_warm_lighting",
            cube_positions={
                "cube_red": (0.26, -0.12, 0.465),
                "cube_blue": (0.10, 0.04, 0.465),
                "cube_green": (0.24, 0.16, 0.465),
            },
            diffuse_scale=1.35,
            ambient_scale=1.20,
            headlight_scale=1.20,
            light_tint=(1.05, 0.98, 0.90),
        ),
    ]

    output_dir = DEFAULT_OUTPUT_DIR / "tests"
    results = [evaluate_scenario(s, output_dir) for s in scenarios]

    total_expected = len(scenarios) * 3
    total_detected = sum(sum(1 for ok in r["detected"].values() if ok) for r in results)
    total_false_positives = sum(int(r["false_positives"]) for r in results)

    print(f"Perception Test Summary ({len(scenarios)} scenarios, {total_expected} expected cubes):")
    for r in results:
        print(
            f"  - {r['scenario']}: detected={r['detected']}, "
            f"false_positives={r['false_positives']}, "
            f"centroid_err_px={r['pixel_errors']}, "
            f"conf={r['confidences']}, "
            f"image={r['image_path']}"
        )

    accuracy = (total_detected / total_expected) * 100.0
    print(f"Overall recall: {total_detected}/{total_expected} ({accuracy:.1f}%) | False detections: {total_false_positives}")
    return total_detected == total_expected and total_false_positives == 0


if __name__ == "__main__":
    passed = run_all_tests()
    if not passed:
        raise SystemExit(1)
