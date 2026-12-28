import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'disinfect_car'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.*'))),
        (os.path.join('share', package_name, 'config'), glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='DisinfectCar Team',
    maintainer_email='team@example.com',
    description='MentorPi smart line-following disinfection car (ROS 2)',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ir_line_node = disinfect_car.nodes.ir_line_node:main',
            'lidar_node = disinfect_car.nodes.lidar_node:main',
            'ultrasonic_node = disinfect_car.nodes.ultrasonic_node:main',
            'vision_marker_node = disinfect_car.nodes.vision_marker_node:main',
            'vision_lane_node = disinfect_car.nodes.vision_lane_node:main',
            'perception_fusion_node = disinfect_car.nodes.perception_fusion_node:main',
            'mission_fsm_node = disinfect_car.nodes.mission_fsm_node:main',
            'astar_nav_node = disinfect_car.nodes.astar_nav_node:main',
            'semantic_map_node = disinfect_car.nodes.semantic_map_node:main',
            'web_dashboard_node = disinfect_car.nodes.web_dashboard_node:main',
            'debug_monitor_node = disinfect_car.nodes.debug_monitor_node:main',
            'host_control_node = disinfect_car.nodes.host_control_node:main',
        ],
    },
)
