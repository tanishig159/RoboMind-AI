"""Lightweight MuJoCo 3D test environment for RoboMind AI (Phase 1).

Creates a ground plane, table, and three colored cubes (red, blue, green)
with gravity and collision physics, displayed via MuJoCo's native viewer.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer

SCENE_XML = """
<mujoco model="robomind_test_scene">
  <compiler angle="radian" inertiafromgeom="true"/>

  <option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast"/>

  <!-- Keep rendering lightweight for integrated graphics (Intel UHD) -->
  <visual>
    <global offwidth="800" offheight="600"/>
    <quality shadowsize="1024" offsamples="0"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="128" height="128"
             rgb1="0.88 0.90 0.92" rgb2="0.76 0.79 0.83"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="6 6"
              texuniform="true" reflectance="0.05"/>

    <material name="table_top_mat" rgba="0.72 0.56 0.40 1" specular="0.15" shininess="0.2"/>
    <material name="table_leg_mat" rgba="0.28 0.30 0.34 1" specular="0.2" shininess="0.3"/>
  </asset>

  <worldbody>
    <!-- Primary overhead key light and gentle fill light -->
    <light name="key_light" pos="1.0 -1.0 2.5" dir="-0.35 0.35 -0.87"
           diffuse="0.85 0.85 0.85" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill_light" pos="-1.2 1.2 1.8" dir="0.4 -0.4 -0.82"
           diffuse="0.35 0.35 0.38" specular="0.05 0.05 0.05" castshadow="false"/>

    <camera name="overview" pos="1.05 -1.05 1.05" xyaxes="0.707 0.707 0 -0.408 0.408 0.816"/>

    <!-- Ground plane -->
    <geom name="ground" type="plane" pos="0 0 0" size="4 4 0.1"
          material="floor_mat" contype="1" conaffinity="1" condim="3"
          friction="0.8 0.005 0.0001"/>

    <!-- Static table: legs 0.00..0.40 m, tabletop 0.40..0.44 m -->
    <body name="table" pos="0 0 0">
      <geom name="table_top" type="box" pos="0 0 0.42" size="0.45 0.35 0.02"
            material="table_top_mat" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
      <geom name="leg_fl" type="box" pos="-0.40  0.30 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
      <geom name="leg_fr" type="box" pos=" 0.40  0.30 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
      <geom name="leg_bl" type="box" pos="-0.40 -0.30 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
      <geom name="leg_br" type="box" pos=" 0.40 -0.30 0.20" size="0.025 0.025 0.20"
            material="table_leg_mat" contype="1" conaffinity="1"/>
    </body>

    <!-- Three 5 cm cubes spawned just above the tabletop (z=0.44 m) to settle under gravity -->
    <body name="cube_red" pos="-0.15 0.00 0.50">
      <freejoint name="cube_red_joint"/>
      <geom name="cube_red_geom" type="box" size="0.025 0.025 0.025" mass="0.1"
            rgba="0.85 0.18 0.18 1" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
    </body>

    <body name="cube_blue" pos="0.00 0.06 0.54">
      <freejoint name="cube_blue_joint"/>
      <geom name="cube_blue_geom" type="box" size="0.025 0.025 0.025" mass="0.1"
            rgba="0.18 0.40 0.88 1" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
    </body>

    <body name="cube_green" pos="0.15 -0.05 0.58">
      <freejoint name="cube_green_joint"/>
      <geom name="cube_green_geom" type="box" size="0.025 0.025 0.025" mass="0.1"
            rgba="0.18 0.72 0.30 1" contype="1" conaffinity="1" condim="3"
            friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


def run_simulation(duration: float | None = None) -> None:
    """Load the MuJoCo model and run the native interactive viewer."""
    model = mujoco.MjModel.from_xml_string(SCENE_XML)
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.45]
        viewer.cam.distance = 1.45
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -25.0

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
    parser = argparse.ArgumentParser(description="Run RoboMind AI Phase 1 MuJoCo simulation.")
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
