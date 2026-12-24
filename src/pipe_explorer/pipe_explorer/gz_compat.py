"""Gazebo Fortress (Humble 默认) 与 Harmonic (Jazzy 默认) 的命名差异。

源文件按 Harmonic 写法书写，Fortress 下在运行时改名。
如在 Humble 上装的是 ros-humble-ros-gzharmonic，请先 export GZ_VERSION=harmonic。
"""
import os


def is_fortress():
    default = 'fortress' if os.environ.get('ROS_DISTRO') == 'humble' else 'harmonic'
    return os.environ.get('GZ_VERSION', default) == 'fortress'


def convert(text):
    """把 world / URDF / bridge 配置里的名字转成当前 Gazebo 版本的写法。"""
    if not is_fortress():
        return text
    for old, new in (('gz-sim-', 'ignition-gazebo-'), ('gz::sim::', 'ignition::gazebo::'),
                     ('gz.msgs.', 'ignition.msgs.'), ('gz_frame_id', 'ignition_frame_id')):
        text = text.replace(old, new)
    return text


def set_pose_command(world, request):
    """瞬移模型的命令行（静态采集实验用）。"""
    cli, ns = ('ign', 'ignition.msgs') if is_fortress() else ('gz', 'gz.msgs')
    return [cli, 'service', '-s', f'/world/{world}/set_pose', '--reqtype', f'{ns}.Pose',
            '--reptype', f'{ns}.Boolean', '--timeout', '3000', '--req', request]
