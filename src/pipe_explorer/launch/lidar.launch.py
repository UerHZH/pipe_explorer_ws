"""激光里程计实验：直管场景 + 带 16 线雷达的小车匀速直行并录制。
ros2 launch pipe_explorer lidar.launch.py scene:=rich out:=rich.npz headless:=true     # smooth / joints / bumps / rich
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from pipe_explorer.gz_compat import convert
from pipe_explorer.lidar_scene import build


def setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)
    pkg, tmp = share('pipe_explorer'), f'/tmp/pipe_{os.getpid()}'
    diameter = float(arg('diameter'))
    world, _ = build(arg('scene'), diameter, tmp, float(arg('joint_spacing')), int(arg('seed')),
                     float(arg('rtf')))
    urdf = convert(xacro.process_file(
        os.path.join(pkg, 'urdf', 'robot.urdf.xacro'),
        mappings={'camera': 'false', 'tof': 'false', 'lidar3d': 'true',
                  'lidar_noise': arg('lidar_noise')}).toxml())
    with open(os.path.join(pkg, 'config', 'bridge_lidar.yaml')) as f:
        bridge = os.path.join(tmp, 'bridge.yaml')
        with open(bridge, 'w') as out:
            out.write(convert(f.read()))
    gz_args = f'-r {"-s --headless-rendering " if arg("headless") == "true" else ""}{world}'
    sim = {'use_sim_time': True}
    recorder = Node(package='pipe_explorer', executable='record', output='screen', parameters=[
        sim, {'out': os.path.abspath(arg('out')), 'distance': float(arg('distance')),
              'speed': float(arg('speed'))}])
    return [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(share('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items()),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[sim, {'robot_description': ParameterValue(urdf, value_type=str)}]),
        Node(package='ros_gz_sim', executable='create', output='screen', arguments=[
            '-world', 'pipe_world', '-name', 'pipe_bot', '-topic', 'robot_description',
            '-x', '5.5', '-y', '0', '-z', '0.03']),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             parameters=[{'config_file': bridge}]),
        recorder,
        RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=[Shutdown()])),
    ]


def generate_launch_description():
    defaults = {'scene': 'smooth', 'diameter': '0.6', 'joint_spacing': '1.0', 'seed': '1',
                'distance': '5.0', 'speed': '0.15', 'lidar_noise': '0.01', 'out': 'run.npz',
                'headless': 'false', 'rtf': '1.0'}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
                             + [OpaqueFunction(function=setup)])
