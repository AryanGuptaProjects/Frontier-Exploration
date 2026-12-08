"""ROS 2 'explorer' node for frontier-based exploration using SLAM and Nav2."""

import math
import random
from typing import List, Optional, Tuple

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point, PoseStamped, Quaternion, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from explorer.frontier_detector import (
    FrontierResult,
    find_initial_free_space_goal,
    find_nearest_frontier_cluster,
)


def _quaternion_to_yaw(q: Quaternion) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def _yaw_to_quaternion(yaw: float) -> Quaternion:
    half = 0.5 * yaw
    return Quaternion(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half))


class ExplorerNode(Node):
    """Subscribes to SLAM /map, clusters 0-cells bordering -1, and sends centroids to Nav2."""

    def __init__(self) -> None:
        super().__init__('explorer')

        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('nav2_action_name', 'navigate_to_pose')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('min_cluster_size', 5)
        self.declare_parameter('safety_radius_m', 0.25)
        self.declare_parameter('occupied_threshold', 50)
        self.declare_parameter('goal_hysteresis_m', 0.4)
        self.declare_parameter('preempt_on_better_goal', True)
        self.declare_parameter('blacklist_radius_m', 0.5)
        self.declare_parameter('blacklist_duration_sec', 30.0)
        self.declare_parameter('stuck_timeout_sec', 3.0)
        self.declare_parameter('stuck_min_move_m', 0.05)
        self.declare_parameter('map_transient_local', True)
        self.declare_parameter('publish_markers', True)

        self._map_topic = str(self.get_parameter('map_topic').value)
        self._nav2_action_name = str(self.get_parameter('nav2_action_name').value)
        self._map_frame = str(self.get_parameter('map_frame').value)
        self._robot_frame = str(self.get_parameter('robot_frame').value)
        self._min_cluster_size = int(self.get_parameter('min_cluster_size').value)
        self._safety_radius_m = float(self.get_parameter('safety_radius_m').value)
        self._occupied_threshold = int(self.get_parameter('occupied_threshold').value)
        self._goal_hysteresis_m = float(self.get_parameter('goal_hysteresis_m').value)
        self._preempt_on_better_goal = bool(self.get_parameter('preempt_on_better_goal').value)
        self._blacklist_radius_m = float(self.get_parameter('blacklist_radius_m').value)
        self._blacklist_duration_sec = float(self.get_parameter('blacklist_duration_sec').value)
        self._stuck_timeout_sec = float(self.get_parameter('stuck_timeout_sec').value)
        self._stuck_min_move_m = float(self.get_parameter('stuck_min_move_m').value)
        map_transient_local = bool(self.get_parameter('map_transient_local').value)
        self._publish_markers = bool(self.get_parameter('publish_markers').value)

        map_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=(
                DurabilityPolicy.TRANSIENT_LOCAL
                if map_transient_local
                else DurabilityPolicy.VOLATILE
            ),
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._nav_client = ActionClient(self, NavigateToPose, self._nav2_action_name)
        self._map_sub = self.create_subscription(
            OccupancyGrid,
            self._map_topic,
            self._on_map,
            map_qos,
        )
        self._marker_pub = (
            self.create_publisher(MarkerArray, '~/frontiers', 10)
            if self._publish_markers
            else None
        )
        self._cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self._latest_map: Optional[OccupancyGrid] = None
        self._goal_handle = None
        self._goal_in_flight = False
        self._sending_goal = False
        self._active_goal_xy: Optional[Tuple[float, float]] = None
        self._goal_seq = 0
        self._blacklist: List[Tuple[float, float, float]] = []  # (x, y, expiry_sec)
        self._exploration_complete_logged = False
        self._initial_move_done = False
        self._initial_drive_active = False
        self._initial_drive_end_sec: Optional[float] = None
        self._initial_drive_angular_z = 0.0
        self._last_progress_xy: Optional[Tuple[float, float]] = None
        self._last_progress_time_sec: Optional[float] = None

        # Retry timer handles startup ordering (waiting for TF or Nav2 server).
        self._retry_timer = self.create_timer(1.0, self._on_retry_timer)
        self._initial_drive_timer = self.create_timer(0.1, self._on_initial_drive_timer)
        self._stuck_timer = self.create_timer(0.5, self._on_stuck_timer)

        self.get_logger().info(
            f"Explorer node started: map_topic='{self._map_topic}', "
            f"nav2_action='{self._nav2_action_name}', "
            f"frames='{self._map_frame}' -> '{self._robot_frame}'"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _prune_blacklist(self) -> List[Tuple[float, float]]:
        now = self._now_sec()
        self._blacklist = [entry for entry in self._blacklist if entry[2] > now]
        return [(x, y) for x, y, _ in self._blacklist]

    def _add_to_blacklist(self, xy: Tuple[float, float]) -> None:
        if self._blacklist_duration_sec <= 0.0:
            return
        expiry = self._now_sec() + self._blacklist_duration_sec
        self._blacklist.append((xy[0], xy[1], expiry))
        self.get_logger().warn(
            f'Blacklisted unreachable frontier ({xy[0]:.2f}, {xy[1]:.2f}) '
            f'for {self._blacklist_duration_sec:.0f}s.'
        )

    def _get_robot_xy(self) -> Optional[Tuple[float, float]]:
        try:
            tf = self._tf_buffer.lookup_transform(
                self._map_frame,
                self._robot_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.1),
            )
            return (tf.transform.translation.x, tf.transform.translation.y)
        except TransformException as exc:
            self.get_logger().debug(
                f"Waiting for TF '{self._map_frame}' -> '{self._robot_frame}': {exc}"
            )
            return None

    def _get_robot_yaw(self) -> float:
        try:
            tf = self._tf_buffer.lookup_transform(
                self._map_frame,
                self._robot_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.1),
            )
            return _quaternion_to_yaw(tf.transform.rotation)
        except TransformException:
            return 0.0

    def _on_initial_drive_timer(self) -> None:
        if not self._initial_drive_active:
            return
        if self._initial_drive_end_sec is not None and self._now_sec() >= self._initial_drive_end_sec:
            self._cmd_vel_pub.publish(Twist())
            self._initial_drive_active = False
            self._initial_move_done = True
            self._last_progress_xy = None
            self._last_progress_time_sec = None
            self.get_logger().info('Initial drive complete. Handing over to frontier exploration.')
            if self._latest_map is not None:
                self._process_map(self._latest_map)
            return
        cmd = Twist()
        cmd.linear.x = 0.25
        cmd.angular.z = self._initial_drive_angular_z
        self._cmd_vel_pub.publish(cmd)

    def _on_stuck_timer(self) -> None:
        if not self._initial_move_done or self._initial_drive_active:
            return
        if not self._goal_in_flight and not self._sending_goal:
            return
        if self._stuck_timeout_sec <= 0.0:
            return

        now = self._now_sec()
        if now <= 0.0:
            return

        robot_xy = self._get_robot_xy()
        if robot_xy is None:
            return

        if (
            self._last_progress_xy is None
            or self._last_progress_time_sec is None
            or now < self._last_progress_time_sec
        ):
            self._last_progress_xy = robot_xy
            self._last_progress_time_sec = now
            return

        moved = math.hypot(
            robot_xy[0] - self._last_progress_xy[0],
            robot_xy[1] - self._last_progress_xy[1],
        )
        if moved >= self._stuck_min_move_m:
            self._last_progress_xy = robot_xy
            self._last_progress_time_sec = now
            return

        if now - self._last_progress_time_sec >= self._stuck_timeout_sec:
            skipped_xy = self._active_goal_xy
            self.get_logger().warn(
                f'Rover has not moved >= {self._stuck_min_move_m:.2f}m for '
                f'{self._stuck_timeout_sec:.1f}s; skipping current frontier and switching target.'
            )
            self._goal_seq += 1
            if self._goal_handle is not None:
                self._goal_handle.cancel_goal_async()
                self._goal_handle = None
            self._goal_in_flight = False
            self._sending_goal = False
            self._active_goal_xy = None
            self._last_progress_xy = robot_xy
            self._last_progress_time_sec = now

            if skipped_xy is not None:
                self._add_to_blacklist(skipped_xy)

            if self._latest_map is not None:
                self._process_map(self._latest_map)

    def _on_map(self, msg: OccupancyGrid) -> None:
        self._latest_map = msg
        self._process_map(msg)

    def _on_retry_timer(self) -> None:
        if self._latest_map is not None and not self._goal_in_flight and not self._sending_goal:
            self._process_map(self._latest_map)

    def _process_map(self, msg: OccupancyGrid) -> None:
        width = int(msg.info.width)
        height = int(msg.info.height)
        resolution = float(msg.info.resolution)
        if width <= 0 or height <= 0 or resolution <= 0.0:
            self.get_logger().warn('Received invalid OccupancyGrid metadata; skipping.')
            return

        if len(msg.data) != width * height:
            self.get_logger().warn(
                f'OccupancyGrid data length ({len(msg.data)}) != {width}x{height}; skipping.'
            )
            return

        robot_xy = self._get_robot_xy()
        if robot_xy is None:
            return

        grid = np.asarray(msg.data, dtype=np.int8).reshape((height, width))
        origin_xy = (
            float(msg.info.origin.position.x),
            float(msg.info.origin.position.y),
        )
        origin_yaw = _quaternion_to_yaw(msg.info.origin.orientation)

        if not self._initial_move_done:
            if self._initial_drive_active:
                return
            initial_xy = find_initial_free_space_goal(
                grid=grid,
                resolution=resolution,
                origin_xy=origin_xy,
                robot_xy=robot_xy,
                origin_yaw=origin_yaw,
                safety_radius_m=self._safety_radius_m,
                occupied_threshold=self._occupied_threshold,
            )
            if initial_xy is not None:
                target_yaw = math.atan2(initial_xy[1] - robot_xy[1], initial_xy[0] - robot_xy[0])
                robot_yaw = self._get_robot_yaw()
                angle_diff = math.atan2(
                    math.sin(target_yaw - robot_yaw),
                    math.cos(target_yaw - robot_yaw),
                )
                self._initial_drive_angular_z = max(-0.5, min(0.5, 0.8 * angle_diff))
                self._initial_drive_end_sec = self._now_sec() + 3.5
                self._initial_drive_active = True
                self.get_logger().info(
                    f'Initial drive toward safe free-space (0) direction '
                    f'({initial_xy[0]:.2f}, {initial_xy[1]:.2f}) for 3.5s.'
                )
                return
            self._initial_move_done = True

        result = find_nearest_frontier_cluster(
            grid=grid,
            resolution=resolution,
            origin_xy=origin_xy,
            robot_xy=robot_xy,
            origin_yaw=origin_yaw,
            min_cluster_size=self._min_cluster_size,
            safety_radius_m=self._safety_radius_m,
            occupied_threshold=self._occupied_threshold,
            blacklist=self._prune_blacklist(),
            blacklist_radius_m=self._blacklist_radius_m,
        )

        self._publish_frontier_markers(result)

        if not result.has_unknown:
            if not self._exploration_complete_logged:
                self.get_logger().info('No -1 (unknown) cells left in map. Exploration complete!')
                self._exploration_complete_logged = True
            return

        self._exploration_complete_logged = False

        if result.target is None:
            self.get_logger().info(
                'Unknown (-1) cells remain, but no reachable safe frontier cluster of 0-cells '
                'met the filter criteria.'
            )
            return

        goal_xy = result.target.centroid_xy

        if self._sending_goal:
            return

        if self._goal_in_flight and self._active_goal_xy is not None:
            if not self._preempt_on_better_goal:
                return
            delta = math.hypot(
                goal_xy[0] - self._active_goal_xy[0],
                goal_xy[1] - self._active_goal_xy[1],
            )
            if delta < self._goal_hysteresis_m:
                return

        self._send_nav2_goal(goal_xy, robot_xy, result.target.size, result.target.distance_to_robot)

    def _send_nav2_goal(
        self,
        goal_xy: Tuple[float, float],
        robot_xy: Tuple[float, float],
        cluster_size: int,
        distance_m: float,
    ) -> None:
        if not self._nav_client.server_is_ready():
            if not self._nav_client.wait_for_server(timeout_sec=0.5):
                self.get_logger().warn(
                    f"Nav2 action server '{self._nav2_action_name}' not available yet."
                )
                return

        yaw = math.atan2(goal_xy[1] - robot_xy[1], goal_xy[0] - robot_xy[0])

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = self._map_frame
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(goal_xy[0])
        goal_msg.pose.pose.position.y = float(goal_xy[1])
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation = _yaw_to_quaternion(yaw)

        if not self._goal_in_flight and not self._sending_goal:
            self._last_progress_xy = robot_xy
            self._last_progress_time_sec = self._now_sec()

        self._goal_seq += 1
        seq = self._goal_seq
        self._sending_goal = True
        self._active_goal_xy = goal_xy

        self.get_logger().info(
            f'Sending frontier centroid to Nav2: ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}) '
            f'[cluster_cells={cluster_size}, dist={distance_m:.2f}m]'
        )

        send_future = self._nav_client.send_goal_async(goal_msg)
        send_future.add_done_callback(lambda fut, s=seq, g=goal_xy: self._on_goal_response(fut, s, g))

    def _on_goal_response(self, future, seq: int, goal_xy: Tuple[float, float]) -> None:
        if seq != self._goal_seq:
            return
        self._sending_goal = False

        try:
            goal_handle = future.result()
        except Exception as exc:
            self.get_logger().error(f'Failed to send Nav2 goal: {exc}')
            self._goal_in_flight = False
            self._active_goal_xy = None
            return

        if not goal_handle.accepted:
            self.get_logger().warn(
                f'Nav2 rejected goal ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}).'
            )
            self._goal_in_flight = False
            self._active_goal_xy = None
            self._add_to_blacklist(goal_xy)
            if self._latest_map is not None:
                self._process_map(self._latest_map)
            return

        self._goal_handle = goal_handle
        self._goal_in_flight = True
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(lambda fut, s=seq, g=goal_xy: self._on_goal_result(fut, s, g))

    def _on_goal_result(self, future, seq: int, goal_xy: Tuple[float, float]) -> None:
        if seq != self._goal_seq:
            return

        self._goal_in_flight = False
        self._goal_handle = None
        self._active_goal_xy = None

        try:
            response = future.result()
            status = response.status
        except Exception as exc:
            self.get_logger().error(f'Error retrieving Nav2 goal result: {exc}')
            return

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(
                f'Reached frontier centroid ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}).'
            )
        elif status == GoalStatus.STATUS_CANCELED:
            self.get_logger().info(
                f'Goal ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}) was canceled.'
            )
        else:
            self.get_logger().warn(
                f'Nav2 failed to reach ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}) '
                f'with status={status}.'
            )
            self._add_to_blacklist(goal_xy)

        if self._latest_map is not None:
            self._process_map(self._latest_map)

    def _publish_frontier_markers(self, result: FrontierResult) -> None:
        if self._marker_pub is None:
            return

        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()

        clear_marker = Marker()
        clear_marker.header.frame_id = self._map_frame
        clear_marker.header.stamp = now
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        if result.clusters:
            centroids_marker = Marker()
            centroids_marker.header.frame_id = self._map_frame
            centroids_marker.header.stamp = now
            centroids_marker.ns = 'frontier_centroids'
            centroids_marker.id = 1
            centroids_marker.type = Marker.SPHERE_LIST
            centroids_marker.action = Marker.ADD
            centroids_marker.scale.x = 0.18
            centroids_marker.scale.y = 0.18
            centroids_marker.scale.z = 0.18
            centroids_marker.color.r = 0.1
            centroids_marker.color.g = 0.6
            centroids_marker.color.b = 1.0
            centroids_marker.color.a = 0.85
            centroids_marker.points = [
                Point(x=float(c.centroid_xy[0]), y=float(c.centroid_xy[1]), z=0.05)
                for c in result.clusters
            ]
            marker_array.markers.append(centroids_marker)

        if result.target is not None:
            target_marker = Marker()
            target_marker.header.frame_id = self._map_frame
            target_marker.header.stamp = now
            target_marker.ns = 'selected_frontier'
            target_marker.id = 2
            target_marker.type = Marker.SPHERE
            target_marker.action = Marker.ADD
            target_marker.pose.position.x = float(result.target.centroid_xy[0])
            target_marker.pose.position.y = float(result.target.centroid_xy[1])
            target_marker.pose.position.z = 0.10
            target_marker.pose.orientation.w = 1.0
            target_marker.scale.x = 0.28
            target_marker.scale.y = 0.28
            target_marker.scale.z = 0.28
            target_marker.color.r = 0.1
            target_marker.color.g = 0.95
            target_marker.color.b = 0.2
            target_marker.color.a = 1.0
            marker_array.markers.append(target_marker)

        self._marker_pub.publish(marker_array)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExplorerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
