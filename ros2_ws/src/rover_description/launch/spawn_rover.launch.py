import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_rover_description = get_package_share_directory('rover_description')
    urdf_path = os.path.join(pkg_rover_description, 'urdf', 'rover.urdf.xacro')
    bridge_config_path = os.path.join(pkg_rover_description, 'config', 'gz_bridge.yaml')
    ekf_config_path = os.path.join(pkg_rover_description, 'config', 'ekf.yaml')

    # Robot State Publisher - publishes static TFs:
    # base_footprint -> base_link -> lidar_link / camera_link / imu_link
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'robot_description': ParameterValue(Command(['xacro ', urdf_path]), value_type=str),
            'use_sim_time': True,
            'publish_frequency': 50.0,
        }],
        output='screen'
    )

    # Spawn Rover in Gazebo
    spawn_rover_node = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'rover',
            '-topic', 'robot_description',
            '-x', '0.0', '-y', '0.0', '-z', '0.5'
        ],
        output='screen'
    )

    # ROS <-> Gazebo Bridge (clock, scan, odom, imu, cmd_vel, joint_states, camera)
    gz_bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config_path}],
        output='screen'
    )

    # EKF Node - fuses wheel odometry + IMU for better state estimation
    # Publishes: /odometry/filtered and odom -> base_footprint TF
    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        parameters=[ekf_config_path],
        output='screen'
    )

    return LaunchDescription([
        robot_state_publisher_node,
        spawn_rover_node,
        gz_bridge_node,
        ekf_node,
    ])
