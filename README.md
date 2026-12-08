# Single Rover Frontier Exploration

A ROS 2 workspace for autonomous single-rover mapping and frontier-based exploration in Gazebo simulation using `slam_toolbox`, `robot_localization` (EKF), Nav2, and a custom Python `explorer` package.

---

## Workspace Structure

```text
single_rover_exploration/
└── ros2_ws/
    └── src/
        ├── dream_world/        # Gazebo Harmonic simulation worlds & launch files
        ├── rover_description/  # Rover URDF/Xacro, Gazebo bridge, EKF, SLAM, & Nav2 configs
        └── explorer/           # Frontier-based autonomous exploration package
```

### Packages

1. **`dream_world`**
   - Launches Gazebo Harmonic (`gz sim`) via `launch/world.launch.py` and includes `rover_description/launch/spawn_rover.launch.py`.
   - Includes warehouse test worlds under `worlds/nxp_aim_india_2025/` (`warehouse_1.sdf` – `warehouse_4.sdf`).
2. **`rover_description`**
   - Defines the differential-drive rover URDF/Xacro (`urdf/rover.urdf.xacro`) with LiDAR, IMU, and camera sensors.
   - Spawns the rover, launches `robot_state_publisher`, `ros_gz_bridge` (`config/gz_bridge.yaml`), and `robot_localization` EKF (`config/ekf.yaml`) via `launch/spawn_rover.launch.py`.
   - Launches `slam_toolbox` (`async_slam_toolbox_node` with `config/mapper_param.yaml`) via `launch/slam_launch.py`.
   - Provides Nav2 parameters (`config/nav2.yaml`) and localization/controller configs (`config/`).
3. **`explorer`**
   - Implements autonomous frontier detection, clustering, safety filtering, target selection, stuck recovery, blacklisting, and Nav2 goal management.

---

## How `explorer` Works

The `explorer` package is split into two modules:

- **`explorer/frontier_detector.py`** — Pure NumPy/Python 2D occupancy grid processing and frontier selection logic (independent of ROS 2, unit-tested directly).
- **`explorer/explorer_node.py`** — The ROS 2 lifecycle/runtime wrapper (`ExplorerNode`, registered as the `explorer` console script) that subscribes to `/map`, tracks TF poses, drives the initial bootstrap motion, sends/preempts `NavigateToPose` goals, handles stuck/unreachable recovery, and publishes RViz visualization markers.

---

### 1. Frontier Detection & Clustering (`frontier_detector.py`)

Given a 2D `nav_msgs/msg/OccupancyGrid` reshaped into an `int8` NumPy matrix of shape `(height, width)` (with ROS grid semantics: `-1` = unknown, `0` = free, `1..100` = occupancy probability):

#### Step-by-step Algorithm (`find_nearest_frontier_cluster`)

1. **Grid & Unknown Check**
   - Validates `grid.ndim == 2`, non-empty array, and `resolution > 0`.
   - Checks `unknown = (grid == -1)`. If no `-1` cells exist, returns `FrontierResult(has_unknown=False, target=None, clusters=[])`, signaling that exploration is complete.
   - Extracts free cells (`free_mask = (grid == 0)`).

2. **Frontier Cell Extraction (4-Connected Adjacency)**
   - Identifies all free cells (`0`) that have at least one **4-connected** (N/S/E/W) unknown (`-1`) neighbor (`frontier_mask = free_mask & unknown_adj`).

3. **Obstacle Safety Dilation**
   - Marks occupied cells where `grid > occupied_threshold` (default `50`).
   - Converts `safety_radius_m` (default `0.25 m`) into grid cells: `ceil(safety_radius_m / resolution)`.
   - Dilates the occupied mask with a circular structuring element (`_dilate_mask`) to build `unsafe_mask`.
   - Computes `safe_free_mask = free_mask & (~unsafe_mask)` so centroids are never placed too close to walls or obstacles.

4. **8-Connected Component Clustering**
   - Groups `True` pixels in `frontier_mask` into **8-connected** clusters via BFS (`_extract_8_connected_clusters`).
   - Filters out noise clusters smaller than `min_cluster_size` (default `5` cells).

5. **Safe Centroid Selection (`_pick_safe_centroid_cell`)**
   - Computes the geometric mean `(mean_r, mean_c)` of each cluster.
   - Selects the goal cell in priority order:
     1. Use `(mean_r, mean_c)` directly if its rounded cell is in `safe_free_mask`.
     2. Otherwise, pick the closest cell to `(mean_r, mean_c)` within the cluster that lies in `safe_free_mask`.
     3. Otherwise, search a local window of radius `max(safety_cells + 4, 6)` cells around the centroid for the nearest cell in `safe_free_mask`.
     4. Only if `safety_radius_m <= 0` (`safety_cells == 0`), fall back to the nearest cell in `free_mask`.
     5. If no safe cell exists, discard the cluster.

6. **Grid-to-World Coordinate Transform (`cell_to_world`)**
   - Converts fractional `(row, col)` to world `(x, y)` in `map` frame using cell centers `(col + 0.5) * resolution`, `(row + 0.5) * resolution`, applying `origin_xy` and `origin_yaw` rotation if the map origin is rotated.

7. **Blacklist Filtering & Target Ranking**
   - Any centroid within `blacklist_radius_m` (default `0.5 m`) of an active blacklisted coordinate (`_is_blacklisted`) is skipped.
   - Valid clusters are sorted by:
     ```python
     valid_clusters.sort(key=lambda c: (-c.size, c.distance_to_robot))
     ```
     That is: **largest frontier cluster first**, breaking ties by **shortest Euclidean distance to the rover**.
   - Returns `FrontierResult(has_unknown=True, target=valid_clusters[0], clusters=valid_clusters)`.

---

### 2. Exploration Runtime & Recovery (`explorer_node.py`)

`ExplorerNode` orchestrates autonomous exploration using `/map`, TF2 (`map -> base_footprint`), Nav2 (`navigate_to_pose`), and `/cmd_vel`:

#### Startup & Initial Bootstrap Drive
- On receiving the first valid map and `map -> base_footprint` transform, if `_initial_move_done` is `False`, the node calls `find_initial_free_space_goal(...)`.
- `find_initial_free_space_goal` finds the largest 8-connected cluster in `safe_free_mask` and picks a safe centroid inside it.
- The rover executes a **3.5-second open-loop drive** on `/cmd_vel` at `linear.x = 0.25 m/s` and proportional `angular.z = clamp(0.8 * angle_diff, -0.5, 0.5)` (`_on_initial_drive_timer` at 10 Hz) toward that free-space direction.
- This forces initial motion and LiDAR/odometry updates so `slam_toolbox` populates an initial map before Nav2 frontier navigation takes over.

#### Goal Dispatch, Hysteresis & Preemption
- Once the initial drive completes, every `/map` update (and a 1.0 s `_retry_timer` while idle) evaluates `find_nearest_frontier_cluster`.
- If a target is selected and no goal is currently active, `ExplorerNode` sends a `NavigateToPose` goal at the selected centroid, oriented toward the vector from `robot_xy` to `goal_xy`.
- If a goal is already in flight and `preempt_on_better_goal` is `True`:
  - A new goal replaces the active goal only if the Euclidean shift from `_active_goal_xy` is at least `goal_hysteresis_m` (default `0.4 m`), preventing goal oscillation on minor map updates.
  - A sequence counter (`_goal_seq`) invalidates stale async Nav2 callbacks whenever goals are preempted or canceled.

#### Stuck Detection & Blacklisting
- **Stuck watchdog (`_on_stuck_timer` at 2 Hz):** While a Nav2 goal is active or being sent, the node monitors rover displacement in `map` frame. If the rover moves less than `stuck_min_move_m` (`0.05 m`) over `stuck_timeout_sec` (`3.0 s` node default / `1.5 s` in `explorer.launch.py`), the active goal is canceled, added to the blacklist, and frontier selection immediately runs again.
- **Nav2 rejection/failure:** If Nav2 rejects a goal or finishes with a status other than `STATUS_SUCCEEDED` or `STATUS_CANCELED`, that centroid is blacklisted.
- **Temporary blacklist expiry:** Blacklisted `(x, y)` coordinates expire after `blacklist_duration_sec` (default `30.0 s`) and are pruned on each map evaluation (`_prune_blacklist`), allowing revisited frontiers to be retried once surrounding areas are mapped.

#### Completion & Visualization
- When `result.has_unknown` becomes `False` (zero `-1` cells remain), the node logs `"No -1 (unknown) cells left in map. Exploration complete!"` once.
- When `publish_markers` is `True`, `ExplorerNode` publishes a `MarkerArray` on `~/frontiers` (after a `DELETEALL` marker):
  - **Blue spheres** (`ns='frontier_centroids'`): all valid candidate frontier centroids.
  - **Green sphere** (`ns='selected_frontier'`): the currently selected target centroid.

---

### 3. ROS 2 Interfaces

| Interface | Name | Type | Notes |
| --- | --- | --- | --- |
| Subscription | `/map` (configurable via `map_topic`) | `nav_msgs/msg/OccupancyGrid` | Reliable; `TRANSIENT_LOCAL` when `map_transient_local:=true` |
| Publisher | `~/frontiers` | `visualization_msgs/msg/MarkerArray` | Published when `publish_markers:=true` |
| Publisher | `/cmd_vel` | `geometry_msgs/msg/Twist` | Used during the 3.5 s initial free-space drive |
| Action Client | `navigate_to_pose` (configurable via `nav2_action_name`) | `nav2_msgs/action/NavigateToPose` | Sends exploration goals to Nav2 |
| TF Lookup | `map` -> `base_footprint` | `tf2_ros` | Configurable via `map_frame` and `robot_frame` |

### 4. Node Parameters

| Parameter | Node Default | `explorer.launch.py` | Description |
| --- | --- | --- | --- |
| `use_sim_time` | `false` (ROS default) | `true` | Use `/clock` simulation time |
| `map_topic` | `'/map'` | `'/map'` | Occupancy grid topic |
| `nav2_action_name` | `'navigate_to_pose'` | `'navigate_to_pose'` | Nav2 `NavigateToPose` action server |
| `map_frame` | `'map'` | `'map'` | Global map TF frame |
| `robot_frame` | `'base_footprint'` | `'base_footprint'` | Rover base TF frame |
| `min_cluster_size` | `5` | `5` | Minimum frontier cells per cluster |
| `safety_radius_m` | `0.25` | `0.25` | Obstacle clearance radius (meters) |
| `occupied_threshold` | `50` | `50` | Cells `> threshold` treated as obstacles |
| `goal_hysteresis_m` | `0.4` | `0.4` | Minimum goal shift before preempting active goal |
| `preempt_on_better_goal` | `true` | `true` | Allow preempting active goal with a better frontier |
| `blacklist_radius_m` | `0.5` | `0.5` | Radius around failed/stuck goals to ignore |
| `blacklist_duration_sec` | `30.0` | `30.0` | Seconds before a blacklisted coordinate expires |
| `stuck_timeout_sec` | `3.0` | `1.5` | Seconds without motion before aborting goal |
| `stuck_min_move_m` | `0.05` | `0.05` | Minimum displacement to count as progress |
| `map_transient_local` | `true` | `true` (default) | Use `TRANSIENT_LOCAL` durability on `/map` |
| `publish_markers` | `true` | `true` (default) | Publish frontier markers on `~/frontiers` |

---

## Building & Running

### Build the Workspace

```bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

### Launch Stack (Separate Terminals, after sourcing `ros2_ws/install/setup.bash`)

1. **Simulation & Rover (Gazebo + Bridge + EKF):**
   ```bash
   ros2 launch dream_world world.launch.py world:=nxp_aim_india_2025/warehouse_1.sdf
   ```
2. **SLAM Toolbox:**
   ```bash
   ros2 launch rover_description slam_launch.py
   ```
3. **Nav2 Navigation Stack** (using `ros2_ws/src/rover_description/config/nav2.yaml`):
   ```bash
   ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true params_file:=$(ros2 pkg prefix rover_description)/share/rover_description/config/nav2.yaml
   ```
4. **Frontier Explorer:**
   ```bash
   ros2 launch explorer explorer.launch.py use_sim_time:=true
   ```

### Running Unit Tests

The frontier detection algorithm has standalone unit tests in `ros2_ws/src/explorer/test/test_frontier_detector.py` (covering completion detection, cluster ranking, rotated map origins, obstacle clearance snapping, noise cluster filtering, blacklisting, and `500x500` grid performance):

```bash
cd ros2_ws
colcon test --packages-select explorer
colcon test-result --verbose
```
Or directly with `pytest`:
```bash
pytest ros2_ws/src/explorer/test/test_frontier_detector.py
```
