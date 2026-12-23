"""路口静态采集实验（对应论文的“完美居中 / 偏离中心”实验）。

把小车瞬移到每个节点中心，朝 4 个方向各拍一组 6 张图，存成 npz，再用 analyze_sets.py 离线分析。
phase=perfect: 精确居中；phase=noise: 在随机方向偏离中心 offset 米。
"""
import math
import os
import subprocess

import numpy as np
import rclpy

from .camera_rig import CameraRig
from .pipe_model import load_network


class Experiment(CameraRig):
    def __init__(self):
        super().__init__('experiment')
        p = lambda n, v: self.declare_parameter(n, v).value
        self.net = load_network(p('network', ''))
        self.data_dir = p('data_dir', 'data')
        self.phase = p('phase', 'perfect')
        self.offset = p('offset', 0.03)
        self.repeats = p('repeats', 1)
        self.only = [x for x in p('nodes', '').split(',') if x]
        self.seed = p('seed', 0)
        self.inset = 0.083          # 死端节点：离端面的距离，和探索器停车位置一致
        self.finished = False

    def centre(self, name):
        pos = self.net['nodes'][name]
        nb = [b if a == name else a for a, b in self.net['pipes'] if name in (a, b)]
        if len(nb) == 1:
            v = self.net['nodes'][nb[0]] - pos
            return pos + v / np.linalg.norm(v) * self.inset
        return pos

    def teleport(self, x, y, yaw):
        req = (f'name: "pipe_bot" position {{x: {x} y: {y} z: 0.035}} '
               f'orientation {{x: 0 y: 0 z: {math.sin(yaw / 2)} w: {math.cos(yaw / 2)}}}')
        subprocess.run(['gz', 'service', '-s', '/world/pipe_world/set_pose', '--reqtype', 'gz.msgs.Pose',
                        '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req', req],
                       capture_output=True)

    def run(self):
        os.makedirs(self.data_dir, exist_ok=True)
        rng = np.random.default_rng(self.seed)
        self.wait(10.0)       # 等相机和云台就绪
        names = self.only or list(self.net['nodes'])
        for name in names:
            c = self.centre(name)
            for h in range(4):
                for r in range(self.repeats):
                    off = np.zeros(2)
                    if self.phase == 'noise':
                        a = rng.uniform(0, 2 * math.pi)
                        off = self.offset * np.array([math.cos(a), math.sin(a)])
                    yaw = h * math.pi / 2
                    path = os.path.join(self.data_dir, f'{self.phase}_{name}_h{h}_r{r}.npz')
                    if os.path.exists(path):       # 断点续采
                        continue
                    self.teleport(c[0] + off[0], c[1] + off[1], yaw)
                    self.wait(2.0)
                    raws, angles, tilts = self.take_set()
                    np.savez_compressed(path, imgs=np.stack(raws), angles=angles, tilts=tilts, node=name, heading=yaw,
                                        pos=c + off, offset=off, phase=self.phase)
                    self.get_logger().info(f'saved {os.path.basename(path)}')
        self.finished = True


def main():
    import threading
    rclpy.init()
    node = Experiment()
    t = threading.Thread(target=node.run, daemon=True)
    t.start()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
