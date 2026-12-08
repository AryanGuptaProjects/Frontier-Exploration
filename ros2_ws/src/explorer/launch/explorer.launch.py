from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (/clock) time if true',
    )

    explorer_node = Node(
        package='explorer',
        executable='explorer',
        name='explorer',
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'map_topic': '/map',
            'nav2_action_name': 'navigate_to_pose',
            'map_frame': 'map',
            'robot_frame': 'base_footprint',
            'min_cluster_size': 5,
            'safety_radius_m': 0.25,
            'occupied_threshold': 50,
            'goal_hysteresis_m': 0.4,
            'preempt_on_better_goal': True,
            'blacklist_radius_m': 0.5,
            'blacklist_duration_sec': 30.0,
            'stuck_timeout_sec':1.5,
            'stuck_min_move_m':0.05,
        }],
        output='screen',
    )

    return LaunchDescription([
        use_sim_time_arg,
        explorer_node,
    ])
