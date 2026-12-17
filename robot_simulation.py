"""Phase 2: Franka Panda robot integration in MuJoCo for RoboMind AI.

Loads the official Google DeepMind MuJoCo Menagerie Franka Emika Panda model
into a tabletop environment with red, blue, and green cubes, a ground plane,
lightweight lighting/camera settings for integrated graphics, and launches the
native MuJoCo viewer.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer

PANDA_XML_PATH = Path(__file__).resolve().parent / "models" / "franka_emika_panda" / "panda.xml"
ROBOT_PREFIX = "panda/"

ARM_JOINT_NAMES = [f"{ROBOT_PREFIX}joint{i}" for i in range(1, 8)]
GRIPPER_JOINT_NAMES = [f"{ROBOT_PREFIX}finger_joint1", f"{ROBOT_PREFIX}finger_joint2"]
ARM_ACTUATOR_NAMES = [f"{ROBOT_PREFIX}actuator{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR_NAME = f"{ROBOT_PREFIX}actuator8"

ENVIRONMENT_XML = """
<mujoco model="robomind_panda_scene">
  <compiler angle="radian" inertiafromgeom="true"/>

  <option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast"/>

  <!-- Lightweight visual configuration for Intel UHD integrated graphics -->
  <visual>
    <global offwidth="800" offheight="600"/>
    <quality shadowsize="1024" offsamples="0"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.88 0.90 0.92" rgb2="0.76 0.79 0.83"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="8 8"
              texuniform="true" reflectance="0.05"/>

    <material name="table_top_mat" rgba="0.72 0.56 0.40 1" specular="0.15" shininess="0.2"/>
    <material name="table_leg_mat" rgba="0.28 0.30 0.34 1" specular="0.2" shininess="0.3"/>
  </asset>

  <worldbody>
    <!-- Primary overhead key light and gentle fill light -->
    <light name="key_light" pos="1.2 -1.2 2.8" dir="-0.35 0.35 -0.87"
           diffuse="0.85 0.85 0.85" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill_light" pos="-1.4 1.4 2.0" dir="0.4 -0.4 -0.82"
           diffuse="0.35 0.35 0.38" specular="0.05 0.05 0.05" castshadow="false"/>

    <camera name="workspace_overview" pos="1.15 -1.15 1.30"
            xyaxes="0.707 0.707 0 -0.408 0.408 0.816"/>

    <!-- Ground plane -->
    <geom name="ground" type="plane" pos="0 0 0" size="5 5 0.1"
          material="floor_mat" contype="1" conaffinity="1" condim="3"
          friction="0.8 0.005 0.0001"/>

    <!-- Static tabletop (0.40..0.44 m) sized to hold robot base and manipulation workspace -->
    <body name="table" pos="0 0 0">
      <geom name="table_top" type="box" pos="0 0 0.42" size="0.55 0.40 0.02"
            material="table_top_mat" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
      <geom name="leg_fl" type="box" pos="-0.48  0.34 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
      <geom name="leg_fr" type="box" pos=" 0.48  0.34 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
      <geom name="leg_bl" type="box" pos="-0.48 -0.34 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
      <geom name="leg_br" type="box" pos=" 0.48 -0.34 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
    </body>

    <!-- Mounting frame for Franka Panda base on the left side of the tabletop, facing +X -->
    <frame name="panda_mount" pos="-0.35 0.00 0.44"/>

    <!-- Three 5 cm cubes placed inside the Panda's reachable tabletop workspace -->
    <body name="cube_red" pos="0.14 -0.14 0.50">
      <freejoint name="cube_red_joint"/>
      <geom name="cube_red_geom" type="box" size="0.025 0.025 0.025" mass="0.1"
            rgba="0.85 0.18 0.18 1" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
    </body>

    <body name="cube_blue" pos="0.20 0.00 0.54">
      <freejoint name="cube_blue_joint"/>
      <geom name="cube_blue_geom" type="box" size="0.025 0.025 0.025" mass="0.1"
            rgba="0.18 0.40 0.88 1" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
    </body>

    <body name="cube_green" pos="0.14 0.14 0.58">
      <freejoint name="cube_green_joint"/>
      <geom name="cube_green_geom" type="box" size="0.025 0.025 0.025" mass="0.1"
            rgba="0.18 0.72 0.30 1" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


def build_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compose the tabletop scene with the Franka Panda model and initialize home pose."""
    if not PANDA_XML_PATH.is_file():
        raise FileNotFoundError(f"Franka Panda XML not found at {PANDA_XML_PATH}")

    scene_spec = mujoco.MjSpec.from_string(ENVIRONMENT_XML)
    panda_spec = mujoco.MjSpec.from_file(str(PANDA_XML_PATH))
    scene_spec.attach(panda_spec, prefix=ROBOT_PREFIX, frame=scene_spec.frame("panda_mount"))

    model = scene_spec.compile()
    data = mujoco.MjData(model)

    # Reset to the Panda's home keyframe so position actuators hold the arm upright.
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, f"{ROBOT_PREFIX}home")
    if home_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)
    return model, data


def print_robot_summary(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Print robot joint, actuator, and gripper metadata for verification."""
    print("Franka Panda loaded successfully.")
    print("Arm joints:")
    for name in ARM_JOINT_NAMES:
        j_id = model.joint(name).id
        q_adr = model.jnt_qposadr[j_id]
        j_range = model.jnt_range[j_id]
        print(f"  - {name}: qpos={data.qpos[q_adr]:.4f} rad, range=[{j_range[0]:.4f}, {j_range[1]:.4f}]")

    print("Gripper joints:")
    for name in GRIPPER_JOINT_NAMES:
        j_id = model.joint(name).id
        q_adr = model.jnt_qposadr[j_id]
        j_range = model.jnt_range[j_id]
        print(f"  - {name}: qpos={data.qpos[q_adr]:.4f} m, range=[{j_range[0]:.4f}, {j_range[1]:.4f}]")

    print("Actuators:")
    for name in [*ARM_ACTUATOR_NAMES, GRIPPER_ACTUATOR_NAME]:
        a_id = model.actuator(name).id
        c_range = model.actuator_ctrlrange[a_id]
        print(f"  - {name}: ctrl={data.ctrl[a_id]:.4f}, ctrlrange=[{c_range[0]:.4f}, {c_range[1]:.4f}]")


def run_simulation(duration: float | None = None) -> None:
    """Launch the native MuJoCo viewer and step the simulation in real time."""
    model, data = build_model()
    print_robot_summary(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.60]
        viewer.cam.distance = 1.85
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -22.0

        start_wall = time.perf_counter()
        while viewer.is_running():
            step_start = time.perf_counter()

            mujoco.mj_step(model, data)
            viewer.sync()

            if duration is not None and (time.perf_counter() - start_wall) >= duration:
                break

            time_until_next_step = model.opt.timestep - (time.perf_counter() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RoboMind AI Phase 2 Franka Panda simulation.")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration in seconds before auto-closing the viewer.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(duration=args.duration)
