"""
SLAM launch file.

Expected to be launched AFTER world.launch.py which already provides:
  - robot_state_publisher (static TFs: base_footprint -> base_link -> lidar_link)
  - ros_gz_bridge (bridges /tf, /odom, /scan, /clock, etc. from Gazebo to ROS)

TF Tree Structure (complete):
  map (published by SLAM Toolbox)
    └── odom (bridged from Gazebo DiffDrive via /tf)
          └── base_footprint (bridged from Gazebo DiffDrive via /tf)
                └── base_link (static from robot_state_publisher)
                      ├── lidar_link (static from robot_state_publisher)
                      └── camera_link (static from robot_state_publisher)
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_rover_description = get_package_share_directory('rover_description')
    slam_config_path = os.path.join(pkg_rover_description, 'config', 'mapper_param.yaml')

    # SLAM Toolbox - subscribes to /scan, looks up TFs, publishes map -> odom
    slam_toolbox_node = Node(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        parameters=[
            slam_config_path,
            {'use_sim_time': True}
        ],
        output='screen'
    )

    return LaunchDescription([
        slam_toolbox_node,
    ])
