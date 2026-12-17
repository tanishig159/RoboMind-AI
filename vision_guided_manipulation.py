"""Phase 4.6: End-to-end vision-guided robotic manipulation for RoboMind AI.

Captures an RGB image from the MuJoCo `workspace_overview` camera, detects
red/blue/green cubes in pixel space (`perception.py`), grounds pixel centroids
to 3D tabletop coordinates via camera ray-plane intersection
(`visual_grounding.py`), and executes autonomous Franka Panda pick-and-place
strictly using the camera-derived 3D object position.

Anti-Leakage Design:
    The perception and motion controller functions never access MuJoCo cube
    ground-truth state (`model.body_pos`, `data.xpos`, or cube free-joint
    `qpos`). Ground-truth state is only read in the separate post-hoc
    evaluation helper (`evaluate_against_ground_truth`) and test suite.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

import mujoco
import mujoco.viewer
import numpy as np

from perception import capture_rgb, detect_cubes, save_annotated_image
from pick_and_place import (
    CUBE_HALF_SIZE,
    DEFAULT_TARGET_POS,
    GRIPPER_CLOSE_CTRL,
    GRIPPER_OPEN_CTRL,
    GRIPPER_PAD_OFFSET_Z,
    TABLE_TOP_Z,
    get_robot_indices,
    move_hand_cartesian,
    step_simulation,
    validate_target_position,
)
from robot_simulation import build_model
from visual_grounding import (
    DEFAULT_OBJECT_PLANE_Z,
    GroundedObject,
    annotate_grounded_image,
    extract_camera_parameters,
    ground_detections,
)

SUPPORTED_OBJECTS = ("red", "blue", "green")
DEFAULT_ANNOTATION_DIR = Path(__file__).resolve().parent / "outputs" / "grounding"


@dataclass(frozen=True)
class VisionGuidedControlResult:
    """Telemetry produced strictly by the vision-guided controller (no GT cube data)."""

    requested_object: str
    selected_label: str
    estimated_object_pos: np.ndarray
    target_pos: np.ndarray
    detection_confidence: float
    pixel_centroid: tuple[float, float]
    all_grounded_objects: list[GroundedObject]
    proprioceptive_grasp_ok: bool
    midair_gripper_qpos: np.ndarray
    final_gripper_qpos: np.ndarray
    sim_time_sec: float
    wall_time_sec: float
    annotated_image_path: Path | None


@dataclass(frozen=True)
class GroundTruthEvaluation:
    """Separate post-hoc evaluation metrics comparing controller outcome to MuJoCo GT."""

    control_result: VisionGuidedControlResult
    initial_gt_pos: np.ndarray
    midair_gt_pos: np.ndarray
    final_gt_pos: np.ndarray
    grounding_error_3d: float
    placement_error_xy: float
    placement_error_3d: float
    grasp_verified: bool
    task_success: bool
    failure_reason: str | None = None


def perceive_and_select_object(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_color: str,
    *,
    plane_z: float = DEFAULT_OBJECT_PLANE_Z,
    save_annotation_path: Path | None = None,
) -> tuple[GroundedObject, list[GroundedObject]]:
    """Capture RGB, detect cubes, ground to 3D, and select the requested color label.

    Strictly uses rendered camera pixels and camera calibration parameters only.
    """
    if object_color not in SUPPORTED_OBJECTS:
        raise ValueError(
            f"Unsupported object '{object_color}'. Choose from {SUPPORTED_OBJECTS}."
        )

    target_label = f"{object_color}_cube"
    cam_params = extract_camera_parameters(model, data)
    rgb = capture_rgb(model, data)
    detections = detect_cubes(rgb)
    grounded_objects = ground_detections(detections, cam_params, plane_z=plane_z)

    if save_annotation_path is not None:
        annotated = annotate_grounded_image(rgb, grounded_objects)
        save_annotated_image(annotated, save_annotation_path)

    matching = [obj for obj in grounded_objects if obj.detection.label == target_label]
    if not matching:
        detected_labels = [obj.detection.label for obj in grounded_objects]
        raise RuntimeError(
            f"Requested object '{target_label}' was not detected by the camera "
            f"(detected: {detected_labels})."
        )

    selected = max(matching, key=lambda obj: obj.detection.confidence)
    if not np.all(np.isfinite(selected.world_pos)):
        raise RuntimeError(f"Projected 3D position for '{target_label}' is non-finite.")

    return selected, grounded_objects


def run_vision_guided_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    object_color: str,
    target_pos: np.ndarray,
    headless: bool = False,
    auto_close: bool = False,
    annotation_path: Path | None = None,
    post_settle_observer: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None,
    midair_observer: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None,
) -> VisionGuidedControlResult:
    """Execute pick-and-place using ONLY camera-derived 3D object coordinates.

    `post_settle_observer` and `midair_observer` are optional read-only callbacks
    for external evaluation code to snapshot state without returning anything to
    or influencing the controller.
    """
    ik_data = mujoco.MjData(model)
    indices = get_robot_indices(model, data)
    robot_base_pos = data.body("panda/link0").xpos.copy()

    # Validate target placement coordinates before starting motion.
    validate_target_position(target_pos, robot_base_pos)

    viewer_ctx = None if headless else mujoco.viewer.launch_passive(model, data)
    viewer = None
    wall_start = time.perf_counter()

    try:
        if viewer_ctx is not None:
            viewer = viewer_ctx.__enter__()
            viewer.cam.lookat[:] = [0.05, 0.00, 0.58]
            viewer.cam.distance = 1.65
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -24.0

        realtime = not headless

        # 1. Allow initial scene physics to settle while arm holds home pose.
        step_simulation(model, data, num_steps=200, viewer=viewer, realtime=realtime)
        if post_settle_observer is not None:
            post_settle_observer(model, data)

        # 2. Perceive and ground objects strictly from camera RGB pixels.
        selected_obj, grounded_objects = perceive_and_select_object(
            model,
            data,
            object_color,
            save_annotation_path=annotation_path,
        )
        estimated_obj_pos = selected_obj.world_pos.copy()

        # Validate estimated pick coordinate lies inside reachable tabletop workspace.
        validate_target_position(estimated_obj_pos, robot_base_pos)

        # Check clearance against other visually grounded cubes on the tabletop.
        for other_obj in grounded_objects:
            if other_obj.detection.label == selected_obj.detection.label:
                continue
            dist_xy = float(np.linalg.norm(target_pos[:2] - other_obj.world_pos[:2]))
            if dist_xy < 0.09:
                raise ValueError(
                    f"Target position {target_pos[:2].tolist()} is too close ({dist_xy:.3f} m) "
                    f"to visually grounded {other_obj.detection.label} at "
                    f"{np.round(other_obj.world_pos[:2], 4).tolist()}."
                )

        hand_pos = data.body(indices.hand_body_id).xpos.copy()

        pre_grasp_pos = np.array(
            [estimated_obj_pos[0], estimated_obj_pos[1], estimated_obj_pos[2] + 0.24]
        )
        grasp_pos = np.array(
            [estimated_obj_pos[0], estimated_obj_pos[1], estimated_obj_pos[2] + GRIPPER_PAD_OFFSET_Z]
        )
        lift_pos = np.array(
            [estimated_obj_pos[0], estimated_obj_pos[1], estimated_obj_pos[2] + 0.26]
        )

        cruise_z = max(lift_pos[2], target_pos[2] + 0.26)
        above_target_pos = np.array([target_pos[0], target_pos[1], cruise_z])
        place_pos = np.array(
            [target_pos[0], target_pos[1], target_pos[2] + GRIPPER_PAD_OFFSET_Z + 0.005]
        )
        retract_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + 0.24])

        # 3. Move above the visually estimated cube pose.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, pre_grasp_pos,
            duration_sec=1.2, gripper_ctrl=GRIPPER_OPEN_CTRL, viewer=viewer, realtime=realtime,
        )

        # 4. Descend to grasp height.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, grasp_pos,
            duration_sec=0.8, gripper_ctrl=GRIPPER_OPEN_CTRL, viewer=viewer, realtime=realtime,
        )

        # 5. Close gripper onto the cube.
        data.ctrl[indices.gripper_actuator_id] = GRIPPER_CLOSE_CTRL
        step_simulation(model, data, num_steps=300, viewer=viewer, realtime=realtime)

        # 6. Lift cube.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, lift_pos,
            duration_sec=0.9, gripper_ctrl=GRIPPER_CLOSE_CTRL, viewer=viewer, realtime=realtime,
        )
        if midair_observer is not None:
            midair_observer(model, data)

        # Proprioceptive grasp verification (purely robot finger joint sensors, no cube state).
        midair_fingers = data.qpos[indices.gripper_qpos_adrs].copy()
        proprioceptive_grasp_ok = bool(
            np.all(midair_fingers > 0.015) and np.all(midair_fingers < 0.032)
        )
        if not proprioceptive_grasp_ok:
            raise RuntimeError(
                f"Proprioceptive grasp check failed after lift: finger_qpos={midair_fingers.tolist()} m "
                "(expected cube-clamped width in (0.015, 0.032) m)."
            )

        # 7. Transport above target position.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, above_target_pos,
            duration_sec=1.2, gripper_ctrl=GRIPPER_CLOSE_CTRL, viewer=viewer, realtime=realtime,
        )

        # 8. Descend to place cube cleanly on the tabletop.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, place_pos,
            duration_sec=0.8, gripper_ctrl=GRIPPER_CLOSE_CTRL, viewer=viewer, realtime=realtime,
        )

        # 9. Open gripper to release cube.
        data.ctrl[indices.gripper_actuator_id] = GRIPPER_OPEN_CTRL
        step_simulation(model, data, num_steps=250, viewer=viewer, realtime=realtime)

        # 10. Retract vertically and return toward home pose.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, retract_pos,
            duration_sec=0.8, gripper_ctrl=GRIPPER_OPEN_CTRL, viewer=viewer, realtime=realtime,
        )
        data.ctrl[indices.arm_actuator_ids] = indices.home_arm_qpos
        step_simulation(model, data, num_steps=350, viewer=viewer, realtime=realtime)

        final_gripper_qpos = data.qpos[indices.gripper_qpos_adrs].copy()
        result = VisionGuidedControlResult(
            requested_object=object_color,
            selected_label=selected_obj.detection.label,
            estimated_object_pos=estimated_obj_pos,
            target_pos=target_pos.copy(),
            detection_confidence=selected_obj.detection.confidence,
            pixel_centroid=selected_obj.detection.centroid,
            all_grounded_objects=grounded_objects,
            proprioceptive_grasp_ok=proprioceptive_grasp_ok,
            midair_gripper_qpos=midair_fingers,
            final_gripper_qpos=final_gripper_qpos,
            sim_time_sec=float(data.time),
            wall_time_sec=time.perf_counter() - wall_start,
            annotated_image_path=annotation_path,
        )

        if viewer is not None and not auto_close:
            print("Vision-guided manipulation finished. Close the MuJoCo viewer window to exit.")
            while viewer.is_running():
                step_simulation(model, data, num_steps=10, viewer=viewer, realtime=True)

        return result
    finally:
        if viewer_ctx is not None:
            viewer_ctx.__exit__(None, None, None)


def evaluate_against_ground_truth(
    control_result: VisionGuidedControlResult,
    initial_gt_pos: np.ndarray,
    midair_gt_pos: np.ndarray,
    final_gt_pos: np.ndarray,
) -> GroundTruthEvaluation:
    """Post-hoc evaluation comparing controller estimates and outcome against MuJoCo GT."""
    grounding_err_3d = float(np.linalg.norm(control_result.estimated_object_pos - initial_gt_pos))
    placement_err_xy = float(np.linalg.norm(final_gt_pos[:2] - control_result.target_pos[:2]))
    placement_err_3d = float(np.linalg.norm(final_gt_pos - control_result.target_pos))

    lifted = (midair_gt_pos[2] - initial_gt_pos[2]) > 0.10
    grasp_verified = bool(control_result.proprioceptive_grasp_ok and lifted)
    tabletop_settled = abs(final_gt_pos[2] - (TABLE_TOP_Z + CUBE_HALF_SIZE)) < 0.015
    gripper_released = bool(np.all(control_result.final_gripper_qpos > 0.035))

    success = grasp_verified and placement_err_xy < 0.025 and tabletop_settled and gripper_released
    reason = None
    if not grasp_verified:
        reason = "Grasp verification failed (cube did not lift cleanly)."
    elif not success:
        reason = "Placement accuracy, tabletop settling, or gripper release tolerance not met."

    return GroundTruthEvaluation(
        control_result=control_result,
        initial_gt_pos=initial_gt_pos,
        midair_gt_pos=midair_gt_pos,
        final_gt_pos=final_gt_pos,
        grounding_error_3d=grounding_err_3d,
        placement_error_xy=placement_err_xy,
        placement_error_3d=placement_err_3d,
        grasp_verified=grasp_verified,
        task_success=success,
        failure_reason=reason,
    )


def run_vision_guided_pipeline(
    *,
    object_color: str = "red",
    target_pos: np.ndarray = DEFAULT_TARGET_POS,
    headless: bool = False,
    auto_close: bool = False,
    annotation_path: Path | None = None,
) -> GroundTruthEvaluation:
    """Build scene, run vision-guided controller, and evaluate against GT post-hoc."""
    model, data = build_model()
    body_name = f"cube_{object_color}"
    gt_snapshots: dict[str, np.ndarray] = {}

    def _capture_initial_gt(_m: mujoco.MjModel, d: mujoco.MjData) -> None:
        if object_color in SUPPORTED_OBJECTS:
            gt_snapshots["initial"] = d.body(body_name).xpos.copy()

    def _capture_midair_gt(_m: mujoco.MjModel, d: mujoco.MjData) -> None:
        if object_color in SUPPORTED_OBJECTS:
            gt_snapshots["midair"] = d.body(body_name).xpos.copy()

    if annotation_path is None:
        annotation_path = DEFAULT_ANNOTATION_DIR / f"vision_guided_{object_color}.png"

    control_result = run_vision_guided_controller(
        model,
        data,
        object_color=object_color,
        target_pos=target_pos,
        headless=headless,
        auto_close=auto_close,
        annotation_path=annotation_path,
        post_settle_observer=_capture_initial_gt,
        midair_observer=_capture_midair_gt,
    )

    final_gt_pos = data.body(body_name).xpos.copy()
    return evaluate_against_ground_truth(
        control_result,
        initial_gt_pos=gt_snapshots["initial"],
        midair_gt_pos=gt_snapshots["midair"],
        final_gt_pos=final_gt_pos,
    )


def print_evaluation(evaluation: GroundTruthEvaluation) -> None:
    """Print perception estimates separately from post-hoc ground-truth evaluation."""
    res = evaluation.control_result
    print(f"Requested object:          {res.requested_object} ({res.selected_label})")
    print(f"Task success:              {evaluation.task_success}")
    print(f"Grasp verified (lift+pad): {evaluation.grasp_verified}")
    print(f"[Control Input] Estimated pos: {np.round(res.estimated_object_pos, 4).tolist()} m "
          f"(pixel={res.pixel_centroid}, conf={res.detection_confidence:.4f})")
    print(f"[Control Input] Target pos:    {np.round(res.target_pos, 4).tolist()} m")
    print(f"[Eval Only] Initial GT pos:    {np.round(evaluation.initial_gt_pos, 4).tolist()} m "
          f"(grounding_err={evaluation.grounding_error_3d:.4f} m)")
    print(f"[Eval Only] Mid-air GT pos:    {np.round(evaluation.midair_gt_pos, 4).tolist()} m")
    print(f"[Eval Only] Final GT pos:      {np.round(evaluation.final_gt_pos, 4).tolist()} m")
    print(f"Placement error (XY / 3D): {evaluation.placement_error_xy:.4f} m / {evaluation.placement_error_3d:.4f} m")
    print(f"Mid-air / Final gripper:   {np.round(res.midair_gripper_qpos, 4).tolist()} / "
          f"{np.round(res.final_gripper_qpos, 4).tolist()} m")
    print(f"Simulated / Wall time:     {res.sim_time_sec:.2f} s / {res.wall_time_sec:.2f} s")
    if res.annotated_image_path:
        print(f"Annotated camera frame:    {res.annotated_image_path}")
    if evaluation.failure_reason:
        print(f"Failure reason:            {evaluation.failure_reason}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RoboMind AI Phase 4.6 vision-guided Franka Panda pick-and-place."
    )
    parser.add_argument(
        "--object",
        choices=SUPPORTED_OBJECTS,
        default="red",
        help="Colored cube to pick and place (default: red).",
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        default=DEFAULT_TARGET_POS.tolist(),
        metavar=("X", "Y", "Z"),
        help="Target world coordinates (meters) to place the selected cube.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run physics and rendering without opening the native MuJoCo viewer.",
    )
    parser.add_argument(
        "--auto-close",
        action="store_true",
        help="Close the native MuJoCo viewer automatically after completion.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    eval_result = run_vision_guided_pipeline(
        object_color=args.object,
        target_pos=np.array(args.target, dtype=np.float64),
        headless=args.headless,
        auto_close=args.auto_close,
    )
    print_evaluation(eval_result)
