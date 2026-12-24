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
from pipe_explorer.pipe_model import build, load_network


def setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)
    pkg = share('pipe_explorer')
    network = arg('network')
    if not network.endswith('.json'):
        network = os.path.join(pkg, 'networks', network + '.json')
    diameter = float(arg('diameter'))
    world, _, _ = build(network, diameter, f'/tmp/pipe_{os.getpid()}', float(arg('pipe_mu')),
                        float(arg('rtf')),
                        open_top=arg('open_top') == 'true')
    mapping, experiment = arg('mapping') == 'true', arg('experiment') == 'true'
    urdf = convert(xacro.process_file(
        os.path.join(pkg, 'urdf', 'robot.urdf.xacro'),
        mappings={'range_noise': arg('range_noise'), 'wheel_mu': arg('wheel_mu'),
                  'cam_size': arg('cam_size'),
                  'camera': 'true' if (mapping or experiment) else 'false',
                  'tof': 'false' if experiment else 'true', 'tof_rate': arg('tof_rate')}).toxml())
    with open(os.path.join(pkg, 'config', 'bridge.yaml')) as f:
        bridge = f'/tmp/pipe_{os.getpid()}/bridge.yaml'
        with open(bridge, 'w') as out:
            out.write(convert(f.read()))
    start = load_network(network)['nodes']
    x, y = start[load_network(network)['start']]
    headless = arg('headless') == 'true'
    gz_args = f'-r {"-s --headless-rendering " if headless else ""}{world}'
    sim_time = {'use_sim_time': True}
    monitor = Node(package='pipe_explorer', executable='monitor', output='screen', parameters=[
        sim_time, {'network': network, 'log_dir': os.path.abspath(arg('log_dir')),
                   'trial': arg('trial'), 'timeout': float(arg('timeout'))}])
    nodes = [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(share('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items()),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[sim_time, {'robot_description': ParameterValue(urdf, value_type=str)}]),
        Node(package='ros_gz_sim', executable='create', output='screen', arguments=[
            '-world', 'pipe_world', '-name', 'pipe_bot', '-topic', 'robot_description',
            '-x', str(x + 0.12), '-y', str(y + float(arg('y_offset'))), '-z', '0.035',
            '-Y', arg('yaw')]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', parameters=[
            {'config_file': bridge}]),
    ]
    cam = {'crop_bottom': float(arg('crop_bottom')), 'highpass': float(arg('highpass')),
           'lowpass': float(arg('lowpass'))}
    if experiment:
        main_node = Node(package='pipe_explorer', executable='junction_experiment', output='screen',
                         parameters=[sim_time, cam, {'network': network, 'data_dir': os.path.abspath(arg('data_dir')),
                                                     'phase': arg('phase'), 'offset': float(arg('offset')),
                                                     'nodes': arg('exp_nodes'), 'seed': int(arg('seed'))}])
    else:
        main_node = monitor
        if arg('explore') == 'true':
            nodes.append(Node(package='pipe_explorer', executable='explorer', output='screen',
                              parameters=[sim_time, {'diameter': diameter, 'speed': float(arg('speed')),
                                                      'survey': mapping}]))
        if mapping:
            nodes.append(Node(package='pipe_explorer', executable='mapper', output='screen',
                              parameters=[sim_time, cam, {
                                  'network': network, 'log_dir': os.path.abspath(arg('log_dir')),
                                  'trial': arg('trial'), 'threshold': float(arg('threshold')),
                                  'av_gate': float(arg('av_gate')),
                                  'active_vision': arg('active_vision') == 'true'}]))
    nodes += [main_node, RegisterEventHandler(OnProcessExit(target_action=main_node, on_exit=[Shutdown()]))]
    return nodes


def generate_launch_description():
    defaults = {'network': 'network', 'diameter': '0.15', 'headless': 'false', 'explore': 'true',
                'range_noise': '0.003', 'wheel_mu': '1.0', 'pipe_mu': '0.9', 'y_offset': '0.0',
                'yaw': '0.0', 'log_dir': 'logs', 'trial': 'run', 'timeout': '300', 'rtf': '1.0', 'speed': '0.05', 'open_top': 'false',
                'cam_size': '320',
                'mapping': 'false', 'experiment': 'false', 'phase': 'perfect', 'offset': '0.03',
                'data_dir': 'data', 'exp_nodes': '', 'seed': '0', 'threshold': '0.23',
                'av_gate': '0.12', 'active_vision': 'false', 'crop_bottom': '0.25', 'highpass': '10.0', 'lowpass': '3.0', 'tof_rate': '20'}
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
        + [OpaqueFunction(function=setup)])
