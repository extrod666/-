"""一键启动 disinfect_car 全部自研 ROS 2 节点。"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('disinfect_car')
    params_file = os.path.join(pkg_share, 'config', 'params.yaml')
    color_hsv_file = os.path.join(pkg_share, 'config', 'color_hsv.yaml')

    enable_web = LaunchConfiguration('enable_web')
    enable_debug = LaunchConfiguration('enable_debug')
    enable_host = LaunchConfiguration('enable_host')

    return LaunchDescription([
        DeclareLaunchArgument(
            'enable_web',
            default_value='true',
            description='是否启动 Web 监控与 CSV 日志记录节点',
        ),
        DeclareLaunchArgument(
            'enable_debug',
            default_value='false',
            description='是否随 launch 启动调试监控节点（推荐另开终端单独 ros2 run 运行）',
        ),
        DeclareLaunchArgument(
            'enable_host',
            default_value='true',
            description='是否启动上位机 HTTP 遥控与信息读取节点（端口 8088）',
        ),
        Node(
            package='disinfect_car',
            executable='ir_line_node',
            name='ir_line_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='lidar_node',
            name='lidar_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='ultrasonic_node',
            name='ultrasonic_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='vision_marker_node',
            name='vision_marker_node',
            output='screen',
            parameters=[params_file, color_hsv_file],
        ),
        Node(
            package='disinfect_car',
            executable='vision_lane_node',
            name='vision_lane_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='perception_fusion_node',
            name='perception_fusion_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='mission_fsm_node',
            name='mission_fsm_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='astar_nav_node',
            name='astar_nav_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='semantic_map_node',
            name='semantic_map_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='disinfect_car',
            executable='web_dashboard_node',
            name='web_dashboard_node',
            output='screen',
            parameters=[params_file],
            condition=IfCondition(enable_web),
        ),
        Node(
            package='disinfect_car',
            executable='debug_monitor_node',
            name='debug_monitor_node',
            output='screen',
            parameters=[params_file, {'clear_screen': False}],
            condition=IfCondition(enable_debug),
        ),
        Node(
            package='disinfect_car',
            executable='host_control_node',
            name='host_control_node',
            output='screen',
            parameters=[params_file],
            condition=IfCondition(enable_host),
        ),
    ])
