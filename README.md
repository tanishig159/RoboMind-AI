# RoboMind AI

A simulation-based robotics platform built in **MuJoCo** on Windows 11, progressing from physics simulation and Franka Emika Panda manipulation to camera-based visual perception as the foundation for future Vision-Language-Action (VLA) research.

> **Project Status**: **Phases 1–4.6 implemented and verified.** VLA and World Model training have **not** been implemented yet.

---

## Implemented Features (Phases 1–4.6)

- **Phase 1 — Lightweight 3D Tabletop Environment** ([test_simulation.py](test_simulation.py))
  - Ground plane, static tabletop, and three `5 cm` dynamic cubes (red, blue, green) with gravity (`-9.81 m/s²`) and collision properties.
  - Lightweight visual settings (`shadowsize="1024"`, `offsamples="0"`) tuned for Intel UHD integrated graphics.
- **Phase 2 — Franka Emika Panda Robot Integration** ([robot_simulation.py](robot_simulation.py))
  - Integrates the official `franka_emika_panda` model from [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) using `mujoco.MjSpec`.
  - Configures 7 revolute arm joints (`panda/joint1`–`panda/joint7`), 2 coupled prismatic gripper finger joints (`panda/finger_joint1`, `panda/finger_joint2`), and 8 position actuators (`panda/actuator1`–`panda/actuator8`), initialized to the `panda/home` keyframe.
- **Phase 3 — Autonomous Pick-and-Place Manipulation** ([pick_and_place.py](pick_and_place.py))
  - 6-DOF damped least-squares inverse kinematics (`solve_ik`) using MuJoCo's `mj_jacBody`, quaternion orientation error (`mju_mat2Quat` / `mju_quat2Vel`), nullspace posture regularization, and joint-limit clamping.
  - Cosine-eased Cartesian pick-and-place trajectory (`pre-grasp -> descend -> close gripper -> lift -> verify mid-air grasp -> transport -> place -> open gripper -> retract`) with configurable `--target X Y Z` coordinates and workspace bounds validation.
- **Phase 4 — Camera-Based RGB Visual Perception** ([perception.py](perception.py), [test_perception.py](test_perception.py))
  - Renders `(480, 640, 3)` RGB frames from the `workspace_overview` camera via `mujoco.Renderer` (CPU/integrated-graphics compatible, no CUDA required).
  - Performs pixel-only OpenCV HSV color segmentation and contour filtering for `red_cube`, `blue_cube`, and `green_cube`, outputting bounding boxes, moment-based pixel centroids, pixel areas, and heuristic confidence scores.
  - Saves annotated output images (example: [outputs/perception/scene_detection.png](outputs/perception/scene_detection.png)).
- **Phase 4.5 — Camera Calibration & Visual Grounding** ([visual_grounding.py](visual_grounding.py), [test_visual_grounding.py](test_visual_grounding.py))
  - Extracts pinhole intrinsics (`fovy=45.0°`, `fx=fy=579.41 px`) and world extrinsics (`cam_xpos`, `cam_xmat`) directly from the MuJoCo `workspace_overview` camera.
  - Casts 3D world rays from 2D pixel centroids and intersects them with the tabletop object-center plane (`z = 0.465 m`) to estimate `(X, Y, Z)` world coordinates without accessing cube state.
  - Saves annotated grounding image ([outputs/grounding/grounded_scene.png](outputs/grounding/grounded_scene.png)).
- **Phase 4.6 — End-to-End Vision-Guided Manipulation** ([vision_guided_manipulation.py](vision_guided_manipulation.py), [test_vision_guided_manipulation.py](test_vision_guided_manipulation.py))
  - Combines RGB capture, HSV cube detection, 2D-to-3D visual grounding, and IK trajectory execution so the Franka Panda picks up a requested color (`--object red|blue|green`) strictly from camera-derived coordinates.
  - Enforces pre-motion target/workspace validation, visually grounded obstacle clearance (`>= 0.09 m`), and robot proprioceptive grasp verification (`finger_qpos`), separating evaluation ground-truth checks from control.

![Phase 4 Camera Perception Demo](outputs/perception/scene_detection.png)

![Phase 4.5 Visual Grounding Demo](outputs/grounding/grounded_scene.png)

---

## Technology Stack

- **OS / Hardware Target**: Windows 11, CPU + Intel UHD integrated graphics (16 GB RAM; no NVIDIA/CUDA required)
- **Language**: Python 3.12
- **Physics & Rendering**: MuJoCo `4.2.0` (`mujoco.MjSpec`, `mujoco.viewer`, `mujoco.Renderer`)
- **Numerics & Vision**: NumPy `2.5.5`, OpenCV (`opencv-python` `5.1.0.95`)

---

## Project Structure

```text
RoboMind/
├── .gitignore
├── README.md
├── test_simulation.py              # Phase 1: Basic tabletop + 3 cubes simulation
├── robot_simulation.py             # Phase 2: Franka Panda tabletop integration
├── pick_and_place.py               # Phase 3: Autonomous IK pick-and-place pipeline
├── perception.py                   # Phase 4: Camera RGB capture & HSV cube detection
├── test_perception.py              # Phase 4: Multi-scene & lighting perception tests
├── visual_grounding.py             # Phase 4.5: Camera calibration & ray-plane 3D grounding
├── test_visual_grounding.py        # Phase 4.5: Edge-case & 5-scenario 3D accuracy tests
├── vision_guided_manipulation.py   # Phase 4.6: End-to-end vision-guided pick-and-place
├── test_vision_guided_manipulation.py # Phase 4.6: Multi-object & error-handling tests
├── requirements.txt                # Pinned Python dependencies
├── models/
│   └── franka_emika_panda/         # Official MuJoCo Menagerie Franka Panda MJCF + meshes
│       ├── LICENSE                 # Apache-2.0 License
│       ├── panda.xml
│       └── assets/
└── outputs/
    ├── grounding/
    │   └── grounded_scene.png      # Annotated Phase 4.5 visual grounding output
    └── perception/
        └── scene_detection.png     # Annotated Phase 4 demonstration output
```

---

## Installation (Windows)

1. Clone the repository and enter the project directory:
   ```powershell
   git clone <your-repo-url>
   cd RoboMind
   ```
2. Create and activate a Python 3.12 virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install the required packages:
   ```powershell
   pip install mujoco==4.2.0 numpy==2.5.5 opencv-python==5.1.0.95
   ```

---

## Usage

Run each phase from the project root using the virtual environment Python:

```powershell
# Phase 1: Tabletop and cubes environment (close window to exit)
.\.venv\Scripts\python.exe test_simulation.py

# Phase 2: Franka Panda robot + tabletop scene
.\.venv\Scripts\python.exe robot_simulation.py

# Phase 3: Autonomous red-cube pick-and-place (interactive viewer)
.\.venv\Scripts\python.exe pick_and_place.py
# Optional custom target or headless run:
.\.venv\Scripts\python.exe pick_and_place.py --target 0.28 -0.22 0.465 --headless

# Phase 4: Camera-based RGB perception demo (saves annotated PNG; add --show for window)
.\.venv\Scripts\python.exe perception.py

# Phase 4: Multi-scenario & lighting perception test suite
.\.venv\Scripts\python.exe test_perception.py

# Phase 4.5: Camera calibration & 2D-to-3D visual grounding demo
.\.venv\Scripts\python.exe visual_grounding.py

# Phase 4.5: Visual grounding accuracy & edge-case tests
.\.venv\Scripts\python.exe test_visual_grounding.py

# Phase 4.6: End-to-end vision-guided pick-and-place (default: red cube -> default target)
.\.venv\Scripts\python.exe vision_guided_manipulation.py
# Pick blue/green cube to a custom target (add --headless or --auto-close):
.\.venv\Scripts\python.exe vision_guided_manipulation.py --object blue --target 0.28 -0.20 0.465 --headless

# Phase 4.6: Vision-guided manipulation test suite
.\.venv\Scripts\python.exe test_vision_guided_manipulation.py
```

---

## Verified Test Results

### Phase 3: Autonomous Pick-and-Place (`pick_and_place.py`)
- **Default target `[0.26, 0.18, 0.465]` (native MuJoCo viewer, `--auto-close`)**:
  - Task success: `True`
  - Initial red cube position: `[0.14, -0.14, 0.4649]` m
  - Final red cube position: `[0.2546, 0.1876, 0.4649]` m
  - XY placement error: `0.0093 m` | 3D error: `0.0093 m`
  - Mid-air grasp verified: `True` | Final gripper `qpos`: `[0.04, 0.04]` m
  - Simulated time: `7.90 s` | Wall time: `16.44 s` (`1.52 s` headless)
- **Alternate target `[0.28, -0.22, 0.465]` (`--headless`)**:
  - Task success: `True`
  - Final red cube position: `[0.2743, -0.2166, 0.4649]` m
  - XY placement error: `0.0066 m` | 3D error: `0.0066 m`
  - Mid-air grasp verified: `True` | Simulated time: `7.90 s` | Wall time: `1.25 s`

### Phase 4: Camera-Based Visual Perception (`test_perception.py`)
Evaluated across **5 scenarios** (`01_default_scene`, `02_spread_positions`, `03_post_pick_place_pose`, `04_dim_lighting` at `0.45x` diffuse/headlight, and `05_bright_warm_lighting` at `1.35x` diffuse):
- **Detection recall**: `15 / 15` cubes (**100.0%**)
- **False detections**: `0`
- **Centroid accuracy** (vs. ground-truth camera projection): `0.47–0.93 px`
- **Confidence range**: `0.8787–0.9809` (`0.9602–0.9715` under standard lighting)

### Phase 4.5: Camera Calibration & Visual Grounding (`test_visual_grounding.py`)
Evaluated across **5 tabletop cube arrangements** (`01_default_scene`, `02_post_pick_and_place`, `03_wide_corners`, `04_diagonal_depth`, `05_shifted_cluster`) plus edge-case checks (parallel ray, behind-camera ray, out-of-bounds pixel):
- **Successful detections & projections**: `15 / 15` (`100.0%`)
- **Mean Euclidean 3D error**: `0.0006 m` (`0.64 mm`)
- **Max Euclidean 3D error**: `0.0016 m` (`1.63 mm`)

### Phase 4.6: Vision-Guided Manipulation (`test_vision_guided_manipulation.py` & Viewer Demo)
- **Headless Test Suite (`test_vision_guided_manipulation.py`)**: `4 / 4` (**100.0%** task success, all grasps verified, plus missing-detection, out-of-bounds target, and visually-occupied target error checks passing):
  - `red_default_target` (`[0.26, 0.18, 0.465]`): XY/3D placement error `0.0077 m` (`sim_t = 7.90 s`)
  - `red_alternate_target` (`[0.28, -0.22, 0.465]`): XY/3D placement error `0.0078 m` (`sim_t = 7.90 s`)
  - `blue_custom_target` (`[0.28, -0.20, 0.465]`): XY/3D placement error `0.0080 m` (`sim_t = 7.90 s`)
  - `green_custom_target` (`[0.28, 0.22, 0.465]`): XY/3D placement error `0.0061 m` (`sim_t = 7.90 s`)
- **Interactive Native Viewer Demo (`vision_guided_manipulation.py --auto-close`)**:
  - `red` cube placed at `[0.2547, 0.1856, 0.4649]` m (XY/3D error `0.0077 m`, grounding error `0.0003 m`, grasp verified `True`, `sim_t = 7.90 s`, `wall_t = 22.19 s`).

---

## Current Limitations

- **Fixed-Height Tabletop Plane Assumption**: `visual_grounding.py` projects 2D centroids onto a known horizontal plane (`z = 0.465 m`, tabletop + `2.5 cm` cube half-height); stacked, elevated, or varying-height objects require depth rendering or multi-view triangulation.
- **Open-Loop Execution After Initial Perception**: `vision_guided_manipulation.py` perceives the scene once before grasping rather than performing continuous visual servoing during approach.
- **HSV & Occlusion Sensitivity**: Color segmentation assumes distinct saturated red, blue, and green objects and an unobstructed line of sight from `workspace_overview`.
- **No Learned Models**: Vision-Language-Action (VLA) policies and World Model training are **not** implemented yet.

---

## Roadmap

- [x] **Phases 1–4**: MuJoCo simulation, Franka Panda integration, IK pick-and-place, and 2D RGB perception.
- [x] **Phases 4.5–4.6**: Camera calibration, ray-plane 3D visual grounding, and closed-input vision-guided manipulation.
- [ ] **Phase 5**: Depth-aware 3D estimation / multi-view perception and closed-loop visual servoing.
- [ ] **Phase 6**: Synthetic demonstration dataset generation (RGB observations, proprioception, and action trajectories).
- [ ] **Phase 7**: Vision-Language-Action (VLA) policy and World Model research integration.

---

## Acknowledgements & License

- The Franka Emika Panda MJCF model and mesh assets in `models/franka_emika_panda/` are sourced from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) and are governed by the [Apache-2.0 License](models/franka_emika_panda/LICENSE).
