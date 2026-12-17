"""Tests and quantitative accuracy evaluation for Phase 4.5 visual grounding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from perception import capture_rgb, detect_cubes, save_annotated_image
from robot_simulation import build_model
from visual_grounding import (
    DEFAULT_OBJECT_PLANE_Z,
    annotate_grounded_image,
    extract_camera_parameters,
    ground_detections,
    intersect_ray_with_plane,
    pixel_to_world_ray,
)

CUBE_BODY_TO_LABEL = {
    "cube_red": "red_cube",
    "cube_blue": "blue_cube",
    "cube_green": "green_cube",
}
LABEL_TO_CUBE_BODY = {v: k for k, v in CUBE_BODY_TO_LABEL.items()}


@dataclass(frozen=True)
class GroundingScenario:
    """Tabletop cube arrangement for evaluating 2D-to-3D visual grounding."""

    name: str
    cube_positions: dict[str, tuple[float, float, float]]


def set_cube_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cube_positions: dict[str, tuple[float, float, float]],
) -> None:
    """Move cubes to target initial poses and settle physics."""
    for body_name, pos in cube_positions.items():
        j_id = model.joint(f"{body_name}_joint").id
        q_adr = model.jnt_qposadr[j_id]
        v_adr = model.jnt_dofadr[j_id]
        data.qpos[q_adr : q_adr + 3] = pos
        data.qpos[q_adr + 3 : q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[v_adr : v_adr + 6] = 0.0

    for _ in range(200):
        mujoco.mj_step(model, data)


def test_ray_edge_cases() -> None:
    """Verify invalid pixels, parallel rays, and behind-camera intersections raise ValueError."""
    model, data = build_model()
    cam_params = extract_camera_parameters(model, data)

    # 1. Parallel horizontal ray on horizontal plane z = 0.465
    try:
        intersect_ray_with_plane(
            ray_origin=np.array([0.0, 0.0, 1.0]),
            ray_dir=np.array([1.0, 0.0, 0.0]),
            plane_point=np.array([0.0, 0.0, DEFAULT_OBJECT_PLANE_Z]),
            plane_normal=np.array([0.0, 0.0, 1.0]),
        )
        raise AssertionError("Expected ValueError for parallel ray.")
    except ValueError:
        pass

    # 2. Ray pointing away from plane (behind camera, t <= 0)
    try:
        intersect_ray_with_plane(
            ray_origin=np.array([0.0, 0.0, 1.0]),
            ray_dir=np.array([0.0, 0.0, 1.0]),
            plane_point=np.array([0.0, 0.0, DEFAULT_OBJECT_PLANE_Z]),
            plane_normal=np.array([0.0, 0.0, 1.0]),
        )
        raise AssertionError("Expected ValueError for behind-camera intersection.")
    except ValueError:
        pass

    # 3. Out-of-bounds pixel coordinate
    try:
        pixel_to_world_ray(-5.0, 240.0, cam_params)
        raise AssertionError("Expected ValueError for out-of-bounds pixel.")
    except ValueError:
        pass

    print("Edge-case checks (parallel ray, behind-camera ray, out-of-bounds pixel): PASS")


def evaluate_scenario(
    scenario: GroundingScenario,
    output_dir: Path,
) -> tuple[list[float], int, int, Path]:
    """Evaluate 3D visual grounding accuracy on one scenario against MuJoCo ground truth."""
    model, data = build_model()
    set_cube_positions(model, data, scenario.cube_positions)

    cam_params = extract_camera_parameters(model, data)
    rgb = capture_rgb(model, data)
    detections = detect_cubes(rgb)
    grounded = ground_detections(detections, cam_params, plane_z=DEFAULT_OBJECT_PLANE_Z)

    annotated = annotate_grounded_image(rgb, grounded)
    saved_path = save_annotated_image(annotated, output_dir / f"{scenario.name}.png")

    grounded_by_label = {}
    for obj in grounded:
        if obj.detection.label not in grounded_by_label:
            grounded_by_label[obj.detection.label] = obj

    errors_m: list[float] = []
    print(f"\nScenario: {scenario.name} (detections={len(detections)}, projections={len(grounded)})")
    for body_name, label in CUBE_BODY_TO_LABEL.items():
        gt_pos = data.body(body_name).xpos.copy()
        obj = grounded_by_label.get(label)
        if obj is None:
            print(f"  - {label}: MISSING | gt={np.round(gt_pos, 4).tolist()}")
            continue

        est_pos = obj.world_pos
        err_3d = float(np.linalg.norm(est_pos - gt_pos))
        errors_m.append(err_3d)
        print(
            f"  - {label}: est={np.round(est_pos, 4).tolist()} m | "
            f"gt={np.round(gt_pos, 4).tolist()} m | err={err_3d:.4f} m ({err_3d * 1000.0:.2f} mm)"
        )

    return errors_m, len(detections), len(grounded), saved_path


def run_all_tests() -> bool:
    """Run edge-case tests and 5 multi-arrangement visual grounding evaluations."""
    test_ray_edge_cases()

    scenarios = [
        GroundingScenario(
            name="01_default_scene",
            cube_positions={
                "cube_red": (0.14, -0.14, 0.465),
                "cube_blue": (0.20, 0.00, 0.465),
                "cube_green": (0.14, 0.14, 0.465),
            },
        ),
        GroundingScenario(
            name="02_post_pick_and_place",
            cube_positions={
                "cube_red": (0.26, 0.18, 0.465),
                "cube_blue": (0.12, -0.18, 0.465),
                "cube_green": (0.30, -0.02, 0.465),
            },
        ),
        GroundingScenario(
            name="03_wide_corners",
            cube_positions={
                "cube_red": (0.02, 0.24, 0.465),
                "cube_blue": (0.36, -0.22, 0.465),
                "cube_green": (0.34, 0.20, 0.465),
            },
        ),
        GroundingScenario(
            name="04_diagonal_depth",
            cube_positions={
                "cube_red": (0.04, -0.20, 0.465),
                "cube_blue": (0.20, 0.00, 0.465),
                "cube_green": (0.36, 0.20, 0.465),
            },
        ),
        GroundingScenario(
            name="05_shifted_cluster",
            cube_positions={
                "cube_red": (0.16, -0.08, 0.465),
                "cube_blue": (0.26, 0.04, 0.465),
                "cube_green": (0.12, 0.12, 0.465),
            },
        ),
    ]

    output_dir = Path(__file__).resolve().parent / "outputs" / "grounding" / "tests"
    all_errors: list[float] = []
    total_expected = len(scenarios) * 3
    total_detections = 0
    total_projections = 0

    for scenario in scenarios:
        errs, n_det, n_proj, _ = evaluate_scenario(scenario, output_dir)
        all_errors.extend(errs)
        total_detections += n_det
        total_projections += n_proj

    mean_err = float(np.mean(all_errors)) if all_errors else float("nan")
    max_err = float(np.max(all_errors)) if all_errors else float("nan")

    print("\n--- Visual Grounding Aggregate Results ---")
    print(f"Scenarios evaluated:       {len(scenarios)}")
    print(f"Successful detections:     {total_detections}/{total_expected}")
    print(f"Successful projections:    {total_projections}/{total_expected}")
    print(f"Matched grounded objects:  {len(all_errors)}/{total_expected}")
    print(f"Mean Euclidean 3D error:   {mean_err:.4f} m ({mean_err * 1000.0:.2f} mm)")
    print(f"Max Euclidean 3D error:    {max_err:.4f} m ({max_err * 1000.0:.2f} mm)")

    return (
        len(all_errors) == total_expected
        and total_detections == total_expected
        and total_projections == total_expected
        and max_err < 0.015
    )


if __name__ == "__main__":
    passed = run_all_tests()
    if not passed:
        raise SystemExit(1)
