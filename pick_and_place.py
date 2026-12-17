"""Phase 3: Autonomous Franka Panda pick-and-place in MuJoCo for RoboMind AI.

Uses damped least-squares inverse kinematics (via MuJoCo's `mj_jacBody`) and
the existing position actuators from `robot_simulation.py` to autonomously pick
up the red cube and place it at a configurable target tabletop position.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time

import mujoco
import mujoco.viewer
import numpy as np

from robot_simulation import (
    ARM_ACTUATOR_NAMES,
    ARM_JOINT_NAMES,
    GRIPPER_ACTUATOR_NAME,
    GRIPPER_JOINT_NAMES,
    build_model,
)

# Tabletop bounds in world coordinates (table_top at z = 0.44 m, 1.10 x 0.80 m)
TABLE_TOP_Z = 0.44
CUBE_HALF_SIZE = 0.025
DEFAULT_TARGET_POS = np.array([0.26, 0.18, TABLE_TOP_Z + CUBE_HALF_SIZE], dtype=np.float64)

# Workspace safety bounds for target placement (reachable and clear of panda_mount)
WORKSPACE_MIN = np.array([-0.05, -0.34, TABLE_TOP_Z + CUBE_HALF_SIZE], dtype=np.float64)
WORKSPACE_MAX = np.array([0.48, 0.34, 0.80], dtype=np.float64)

# Hand-to-fingertip-pad vertical offset from panda.xml:
# left/right_finger z=0.0584 + fingertip_pad_collision_1 z=0.0445 = 0.1029 m
GRIPPER_PAD_OFFSET_Z = 0.103
GRIPPER_OPEN_CTRL = 255.0
GRIPPER_CLOSE_CTRL = 0.0

# Downward-facing end-effector orientation matching Panda home pose
DOWNWARD_HAND_MAT = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class RobotIndices:
    """Cached MuJoCo IDs and address mappings for the Panda arm and gripper."""

    hand_body_id: int
    arm_joint_ids: np.ndarray
    arm_qpos_adrs: np.ndarray
    arm_dof_adrs: np.ndarray
    arm_joint_limits: np.ndarray
    arm_actuator_ids: np.ndarray
    gripper_joint_ids: np.ndarray
    gripper_qpos_adrs: np.ndarray
    gripper_actuator_id: int
    home_arm_qpos: np.ndarray


@dataclass(frozen=True)
class PickAndPlaceResult:
    """Outcome metrics from a pick-and-place run."""

    success: bool
    initial_cube_pos: np.ndarray
    target_pos: np.ndarray
    final_cube_pos: np.ndarray
    position_error_xy: float
    position_error_3d: float
    grasp_verified_midair: bool
    final_gripper_qpos: np.ndarray
    sim_time_sec: float
    wall_time_sec: float
    failure_reason: str | None = None


def get_robot_indices(model: mujoco.MjModel, data: mujoco.MjData) -> RobotIndices:
    """Extract and validate joint, DOF, body, and actuator indices."""
    hand_body_id = model.body("panda/hand").id
    arm_joint_ids = np.array([model.joint(name).id for name in ARM_JOINT_NAMES], dtype=np.int32)
    arm_qpos_adrs = model.jnt_qposadr[arm_joint_ids]
    arm_dof_adrs = model.jnt_dofadr[arm_joint_ids]
    arm_joint_limits = model.jnt_range[arm_joint_ids].copy()
    arm_actuator_ids = np.array([model.actuator(name).id for name in ARM_ACTUATOR_NAMES], dtype=np.int32)

    gripper_joint_ids = np.array([model.joint(name).id for name in GRIPPER_JOINT_NAMES], dtype=np.int32)
    gripper_qpos_adrs = model.jnt_qposadr[gripper_joint_ids]
    gripper_actuator_id = model.actuator(GRIPPER_ACTUATOR_NAME).id

    home_arm_qpos = data.qpos[arm_qpos_adrs].copy()
    return RobotIndices(
        hand_body_id=hand_body_id,
        arm_joint_ids=arm_joint_ids,
        arm_qpos_adrs=arm_qpos_adrs,
        arm_dof_adrs=arm_dof_adrs,
        arm_joint_limits=arm_joint_limits,
        arm_actuator_ids=arm_actuator_ids,
        gripper_joint_ids=gripper_joint_ids,
        gripper_qpos_adrs=gripper_qpos_adrs,
        gripper_actuator_id=gripper_actuator_id,
        home_arm_qpos=home_arm_qpos,
    )


def validate_target_position(target_pos: np.ndarray, robot_base_pos: np.ndarray) -> None:
    """Validate that the target placement pose is inside the safe reachable tabletop."""
    if target_pos.shape != (3,):
        raise ValueError(f"Expected 3D target position, got shape {target_pos.shape}.")
    if np.any(target_pos < WORKSPACE_MIN) or np.any(target_pos > WORKSPACE_MAX):
        raise ValueError(
            f"Target position {target_pos.tolist()} is outside safe tabletop bounds "
            f"[{WORKSPACE_MIN.tolist()}, {WORKSPACE_MAX.tolist()}]."
        )
    horiz_dist = float(np.linalg.norm(target_pos[:2] - robot_base_pos[:2]))
    if horiz_dist < 0.25 or horiz_dist > 0.78:
        raise ValueError(
            f"Target horizontal distance {horiz_dist:.3f} m from robot base is outside "
            "safe Panda manipulation range [0.25, 0.78] m."
        )


def solve_ik(
    model: mujoco.MjModel,
    ik_data: mujoco.MjData,
    indices: RobotIndices,
    target_pos: np.ndarray,
    target_mat: np.ndarray,
    q_init: np.ndarray,
    *,
    max_iters: int = 120,
    pos_tol: float = 1e-3,
    rot_tol: float = 5e-3,
    damping: float = 0.05,
    null_gain: float = 0.15,
    joint_margin: float = 0.02,
) -> np.ndarray:
    """Solve 6-DOF inverse kinematics for panda/hand using damped least squares."""
    q = np.clip(
        q_init.astype(np.float64, copy=True),
        indices.arm_joint_limits[:, 0] + joint_margin,
        indices.arm_joint_limits[:, 1] - joint_margin,
    )

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    quat_err = np.zeros(4, dtype=np.float64)
    err_rot = np.zeros(3, dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)
    eye7 = np.eye(7, dtype=np.float64)

    for _ in range(max_iters):
        ik_data.qpos[indices.arm_qpos_adrs] = q
        mujoco.mj_kinematics(model, ik_data)
        mujoco.mj_comPos(model, ik_data)

        cur_pos = ik_data.body(indices.hand_body_id).xpos
        cur_mat = ik_data.body(indices.hand_body_id).xmat.reshape(3, 3)

        err_pos = target_pos - cur_pos
        rot_diff = target_mat @ cur_mat.T
        mujoco.mju_mat2Quat(quat_err, rot_diff.ravel())
        mujoco.mju_quat2Vel(err_rot, quat_err, 1.0)

        if np.linalg.norm(err_pos) < pos_tol and np.linalg.norm(err_rot) < rot_tol:
            return q

        mujoco.mj_jacBody(model, ik_data, jacp, jacr, indices.hand_body_id)
        J = np.vstack([jacp[:, indices.arm_dof_adrs], jacr[:, indices.arm_dof_adrs]])

        err = np.concatenate([err_pos, err_rot])
        jjt_damped = J @ J.T + (damping ** 2) * eye6
        j_pinv = J.T @ np.linalg.inv(jjt_damped)

        dq_task = j_pinv @ err
        dq_null = (eye7 - j_pinv @ J) @ (null_gain * (indices.home_arm_qpos - q))
        dq = dq_task + dq_null

        max_norm = float(np.max(np.abs(dq)))
        if max_norm > 0.2:
            dq *= 0.2 / max_norm

        q = np.clip(
            q + dq,
            indices.arm_joint_limits[:, 0] + joint_margin,
            indices.arm_joint_limits[:, 1] - joint_margin,
        )

    final_pos_err = float(np.linalg.norm(target_pos - ik_data.body(indices.hand_body_id).xpos))
    if final_pos_err > 0.015:
        raise RuntimeError(
            f"IK failed to converge for target {target_pos.tolist()} "
            f"(remaining position error: {final_pos_err:.4f} m)."
        )
    return q


def step_simulation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    num_steps: int,
    viewer: mujoco.viewer.Handle | None = None,
    realtime: bool = False,
) -> None:
    """Advance physics by `num_steps`, syncing the optional passive viewer."""
    for step_idx in range(num_steps):
        if viewer is not None and not viewer.is_running():
            raise RuntimeError("Simulation viewer was closed before task completion.")

        step_start = time.perf_counter()
        mujoco.mj_step(model, data)

        if viewer is not None and (step_idx % 2 == 0 or step_idx == num_steps - 1):
            viewer.sync()

        if realtime:
            remaining = model.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)


def move_hand_cartesian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ik_data: mujoco.MjData,
    indices: RobotIndices,
    start_pos: np.ndarray,
    goal_pos: np.ndarray,
    duration_sec: float,
    gripper_ctrl: float,
    viewer: mujoco.viewer.Handle | None = None,
    realtime: bool = False,
) -> np.ndarray:
    """Move panda/hand smoothly along a cosine-eased Cartesian segment."""
    total_steps = max(1, int(round(duration_sec / model.opt.timestep)))
    q_seed = data.qpos[indices.arm_qpos_adrs].copy()

    # Re-solve IK at 100 Hz (every 10 physics steps at dt=0.002s) for smooth, fast execution.
    ik_stride = 10
    data.ctrl[indices.gripper_actuator_id] = gripper_ctrl

    for step_idx in range(total_steps):
        if viewer is not None and not viewer.is_running():
            raise RuntimeError("Simulation viewer was closed before task completion.")

        if step_idx % ik_stride == 0 or step_idx == total_steps - 1:
            alpha = (step_idx + 1) / total_steps
            smooth_alpha = 0.5 * (1.0 - np.cos(np.pi * alpha))
            waypoint_pos = (1.0 - smooth_alpha) * start_pos + smooth_alpha * goal_pos
            # Enforce minimum hand height so fingertips stay clear of the tabletop.
            waypoint_pos[2] = max(waypoint_pos[2], TABLE_TOP_Z + GRIPPER_PAD_OFFSET_Z - 0.005)

            q_cmd = solve_ik(
                model,
                ik_data,
                indices,
                waypoint_pos,
                DOWNWARD_HAND_MAT,
                q_seed,
            )
            q_seed = q_cmd
            data.ctrl[indices.arm_actuator_ids] = q_cmd

        step_start = time.perf_counter()
        mujoco.mj_step(model, data)

        if viewer is not None and (step_idx % 4 == 0 or step_idx == total_steps - 1):
            viewer.sync()

        if realtime:
            remaining = model.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)

    return data.body(indices.hand_body_id).xpos.copy()


def execute_pick_and_place(
    target_pos: np.ndarray,
    *,
    headless: bool = False,
    auto_close: bool = False,
) -> PickAndPlaceResult:
    """Run the autonomous red-cube pick-and-place pipeline and return metrics."""
    model, data = build_model()
    ik_data = mujoco.MjData(model)
    indices = get_robot_indices(model, data)

    robot_base_pos = data.body("panda/link0").xpos.copy()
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

        # 1. Let cubes settle on the tabletop while arm holds home pose.
        step_simulation(model, data, num_steps=200, viewer=viewer, realtime=realtime)

        initial_cube_pos = data.body("cube_red").xpos.copy()
        hand_pos = data.body(indices.hand_body_id).xpos.copy()

        # Verify target doesn't overlap the initial red cube or other cubes on the table.
        for other_name in ("cube_blue", "cube_green"):
            other_pos = data.body(other_name).xpos
            if np.linalg.norm(target_pos[:2] - other_pos[:2]) < 0.09:
                raise ValueError(
                    f"Target position {target_pos[:2].tolist()} is too close to {other_name} "
                    f"at {other_pos[:2].tolist()}."
                )

        pre_grasp_pos = np.array([initial_cube_pos[0], initial_cube_pos[1], initial_cube_pos[2] + 0.24])
        grasp_pos = np.array([initial_cube_pos[0], initial_cube_pos[1], initial_cube_pos[2] + GRIPPER_PAD_OFFSET_Z])
        lift_pos = np.array([initial_cube_pos[0], initial_cube_pos[1], initial_cube_pos[2] + 0.26])

        cruise_z = max(lift_pos[2], target_pos[2] + 0.26)
        above_target_pos = np.array([target_pos[0], target_pos[1], cruise_z])
        place_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + GRIPPER_PAD_OFFSET_Z + 0.005])
        retract_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + 0.24])

        # 2. Move above the red cube.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, pre_grasp_pos,
            duration_sec=1.2, gripper_ctrl=GRIPPER_OPEN_CTRL, viewer=viewer, realtime=realtime,
        )

        # 3. Descend toward the red cube.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, grasp_pos,
            duration_sec=0.8, gripper_ctrl=GRIPPER_OPEN_CTRL, viewer=viewer, realtime=realtime,
        )

        # 4. Close the gripper and wait for secure contact.
        data.ctrl[indices.gripper_actuator_id] = GRIPPER_CLOSE_CTRL
        step_simulation(model, data, num_steps=300, viewer=viewer, realtime=realtime)

        # 5. Lift the cube.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, lift_pos,
            duration_sec=0.9, gripper_ctrl=GRIPPER_CLOSE_CTRL, viewer=viewer, realtime=realtime,
        )

        # Verify grasp using actual cube elevation and finger spacing.
        midair_cube_pos = data.body("cube_red").xpos.copy()
        midair_fingers = data.qpos[indices.gripper_qpos_adrs].copy()
        grasp_verified = bool(
            (midair_cube_pos[2] - initial_cube_pos[2]) > 0.10
            and np.all(midair_fingers > 0.015)
            and np.all(midair_fingers < 0.032)
        )
        if not grasp_verified:
            raise RuntimeError(
                f"Grasp verification failed after lift: cube_z={midair_cube_pos[2]:.4f} m, "
                f"fingers={midair_fingers.tolist()} m."
            )

        # 6. Move above the target position.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, above_target_pos,
            duration_sec=1.2, gripper_ctrl=GRIPPER_CLOSE_CTRL, viewer=viewer, realtime=realtime,
        )

        # 7. Descend to place the cube cleanly on the tabletop.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, place_pos,
            duration_sec=0.8, gripper_ctrl=GRIPPER_CLOSE_CTRL, viewer=viewer, realtime=realtime,
        )

        # 8. Open the gripper to release the cube.
        data.ctrl[indices.gripper_actuator_id] = GRIPPER_OPEN_CTRL
        step_simulation(model, data, num_steps=250, viewer=viewer, realtime=realtime)

        # 9. Retract vertically clear of the placed cube and return toward home.
        hand_pos = move_hand_cartesian(
            model, data, ik_data, indices, hand_pos, retract_pos,
            duration_sec=0.8, gripper_ctrl=GRIPPER_OPEN_CTRL, viewer=viewer, realtime=realtime,
        )
        data.ctrl[indices.arm_actuator_ids] = indices.home_arm_qpos
        step_simulation(model, data, num_steps=350, viewer=viewer, realtime=realtime)

        final_cube_pos = data.body("cube_red").xpos.copy()
        final_gripper_qpos = data.qpos[indices.gripper_qpos_adrs].copy()
        pos_err_xy = float(np.linalg.norm(final_cube_pos[:2] - target_pos[:2]))
        pos_err_3d = float(np.linalg.norm(final_cube_pos - target_pos))
        tabletop_settled = abs(final_cube_pos[2] - (TABLE_TOP_Z + CUBE_HALF_SIZE)) < 0.015
        gripper_released = bool(np.all(final_gripper_qpos > 0.035))

        success = grasp_verified and pos_err_xy < 0.025 and tabletop_settled and gripper_released
        result = PickAndPlaceResult(
            success=success,
            initial_cube_pos=initial_cube_pos,
            target_pos=target_pos.copy(),
            final_cube_pos=final_cube_pos,
            position_error_xy=pos_err_xy,
            position_error_3d=pos_err_3d,
            grasp_verified_midair=grasp_verified,
            final_gripper_qpos=final_gripper_qpos,
            sim_time_sec=float(data.time),
            wall_time_sec=time.perf_counter() - wall_start,
            failure_reason=None if success else "Placement accuracy or release tolerance not met.",
        )

        # Keep interactive viewer open after completion unless auto_close is requested.
        if viewer is not None and not auto_close:
            print_result(result)
            print("Pick-and-place finished. Close the MuJoCo viewer window to exit.")
            while viewer.is_running():
                step_simulation(model, data, num_steps=10, viewer=viewer, realtime=True)

        return result
    finally:
        if viewer_ctx is not None:
            viewer_ctx.__exit__(None, None, None)


def print_result(result: PickAndPlaceResult) -> None:
    """Print structured execution metrics for the pick-and-place run."""
    print(f"Task success: {result.success}")
    print(f"Initial red cube pos: {np.round(result.initial_cube_pos, 4).tolist()}")
    print(f"Target position:      {np.round(result.target_pos, 4).tolist()}")
    print(f"Final red cube pos:   {np.round(result.final_cube_pos, 4).tolist()}")
    print(f"XY placement error:   {result.position_error_xy:.4f} m")
    print(f"3D placement error:   {result.position_error_3d:.4f} m")
    print(f"Mid-air grasp check:  {result.grasp_verified_midair}")
    print(f"Final gripper qpos:   {np.round(result.final_gripper_qpos, 4).tolist()} m")
    print(f"Simulated time:       {result.sim_time_sec:.2f} s")
    print(f"Wall execution time:  {result.wall_time_sec:.2f} s")
    if result.failure_reason:
        print(f"Failure reason:       {result.failure_reason}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Franka Panda red-cube pick-and-place.")
    parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        default=DEFAULT_TARGET_POS.tolist(),
        metavar=("X", "Y", "Z"),
        help="Target world coordinates (meters) to place the red cube.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run physics without opening the native MuJoCo viewer.",
    )
    parser.add_argument(
        "--auto-close",
        action="store_true",
        help="Close the native viewer automatically after completing the task.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target = np.array(args.target, dtype=np.float64)
    outcome = execute_pick_and_place(
        target,
        headless=args.headless,
        auto_close=args.auto_close,
    )
    if args.headless or args.auto_close:
        print_result(outcome)
