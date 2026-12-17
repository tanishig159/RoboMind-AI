"""Tests for Phase 4.6 end-to-end vision-guided robotic manipulation."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from robot_simulation import build_model
from vision_guided_manipulation import (
    DEFAULT_ANNOTATION_DIR,
    GroundTruthEvaluation,
    run_vision_guided_controller,
    run_vision_guided_pipeline,
)


def test_missing_detection_handling() -> None:
    """Verify missing target cube in camera view raises RuntimeError before arm motion."""
    model, data = build_model()
    # Move green cube out of camera field of view to simulate a missing object.
    j_id = model.joint("cube_green_joint").id
    q_adr = model.jnt_qposadr[j_id]
    data.qpos[q_adr : q_adr + 3] = [5.0, 5.0, 0.025]
    mujoco.mj_forward(model, data)

    try:
        run_vision_guided_controller(
            model,
            data,
            object_color="green",
            target_pos=np.array([0.26, 0.18, 0.465], dtype=np.float64),
            headless=True,
        )
        raise AssertionError("Expected RuntimeError when green_cube is absent from camera view.")
    except RuntimeError as exc:
        print(f"Missing-detection error test PASS: {exc}")


def test_invalid_target_handling() -> None:
    """Verify out-of-bounds and visually-occupied targets raise ValueError before motion."""
    # 1. Out-of-bounds workspace target
    model, data = build_model()
    try:
        run_vision_guided_controller(
            model,
            data,
            object_color="red",
            target_pos=np.array([2.0, 0.0, 0.465], dtype=np.float64),
            headless=True,
        )
        raise AssertionError("Expected ValueError for out-of-bounds target.")
    except ValueError as exc:
        print(f"Out-of-bounds target test PASS: {exc}")

    # 2. Target colliding with visually grounded blue_cube at ~[0.20, 0.00]
    model2, data2 = build_model()
    try:
        run_vision_guided_controller(
            model2,
            data2,
            object_color="red",
            target_pos=np.array([0.20, 0.00, 0.465], dtype=np.float64),
            headless=True,
        )
        raise AssertionError("Expected ValueError for target overlapping grounded blue_cube.")
    except ValueError as exc:
        print(f"Visually-occupied target test PASS: {exc}")


def run_manipulation_tests() -> bool:
    """Run headless vision-guided pick-and-place tests across all three cube colors."""
    test_missing_detection_handling()
    test_invalid_target_handling()

    cases: list[tuple[str, str, np.ndarray]] = [
        ("red_default_target", "red", np.array([0.26, 0.18, 0.465], dtype=np.float64)),
        ("red_alternate_target", "red", np.array([0.28, -0.22, 0.465], dtype=np.float64)),
        ("blue_custom_target", "blue", np.array([0.28, -0.20, 0.465], dtype=np.float64)),
        ("green_custom_target", "green", np.array([0.28, 0.22, 0.465], dtype=np.float64)),
    ]

    results: list[tuple[str, GroundTruthEvaluation]] = []
    for case_name, color, target in cases:
        ann_path: Path = DEFAULT_ANNOTATION_DIR / "tests_phase46" / f"{case_name}.png"
        ev = run_vision_guided_pipeline(
            object_color=color,
            target_pos=target,
            headless=True,
            annotation_path=ann_path,
        )
        results.append((case_name, ev))

    successes = sum(1 for _, ev in results if ev.task_success)
    total = len(results)
    success_rate = (successes / total) * 100.0

    print("\n=== Phase 4.6 Vision-Guided Manipulation Test Report ===")
    for case_name, ev in results:
        ctrl = ev.control_result
        print(
            f"- {case_name} (object={ctrl.requested_object}): "
            f"success={ev.task_success}, grasp_verified={ev.grasp_verified}, "
            f"est_pos={np.round(ctrl.estimated_object_pos, 4).tolist()}, "
            f"gt_init={np.round(ev.initial_gt_pos, 4).tolist()}, "
            f"target={np.round(ctrl.target_pos, 4).tolist()}, "
            f"gt_final={np.round(ev.final_gt_pos, 4).tolist()}, "
            f"err_xy={ev.placement_error_xy:.4f} m, err_3d={ev.placement_error_3d:.4f} m, "
            f"sim_t={ctrl.sim_time_sec:.2f} s"
        )
        if ev.failure_reason:
            print(f"    failure_reason={ev.failure_reason}")

    print(f"Task success rate: {successes}/{total} ({success_rate:.1f}%)")
    return successes == total


if __name__ == "__main__":
    passed = run_manipulation_tests()
    if not passed:
        raise SystemExit(1)
