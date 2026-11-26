import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_cfg = os.path.join(get_package_share_directory('tb3_lane_follower'),
                               'config', 'lane_follower.yaml')
    default_weights = os.path.expanduser(
        '~/robotics_ws/src/tb3_lane_follower/part2/models/lane_unet_r18.pt')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_cfg),
        DeclareLaunchArgument('enabled', default_value='true',
                              description='false = detect only, robot does not move'),
        DeclareLaunchArgument('detector', default_value='hsv',
                              description="'hsv' = Part 1 colour detector, 'unet' = Part 2 U-Net"),
        DeclareLaunchArgument('unet_weights', default_value=default_weights,
                              description='trained U-Net weights (used when detector:=unet)'),
        Node(package='tb3_lane_follower', executable='lane_follower', name='lane_follower',
             output='screen',
             parameters=[LaunchConfiguration('params_file'),
                         {'enabled': LaunchConfiguration('enabled'),
                          'detector': LaunchConfiguration('detector'),
                          'unet_weights': LaunchConfiguration('unet_weights')}]),
    ])
