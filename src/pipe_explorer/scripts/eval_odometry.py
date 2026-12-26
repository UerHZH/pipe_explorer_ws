#!/usr/bin/env python3
"""离线比较激光里程计在管道里的轴向误差。
依赖: pip install kiss-icp genz-icp numpy matplotlib
用法: python3 eval_odometry.py data/smooth.npz data/joints.npz data/bumps.npz [--voxel 0.03 0.05 0.1]
"""
import argparse
import os

import numpy as np
from genz_icp.config import load_config as genz_config
from genz_icp.genz_icp import GenZICP
from kiss_icp.config import load_config as kiss_config
from kiss_icp.kiss_icp import KissICP


def make_kiss(voxel):
    c = kiss_config(None)
    c.data.max_range, c.data.min_range, c.data.deskew = 5.0, 0.05, False
    c.mapping.voxel_size = voxel                       # 默认 1 m，是给户外车辆的
    c.adaptive_threshold.initial_threshold, c.adaptive_threshold.min_motion_th = 0.1, 0.005
    return KissICP(c)


def make_genz(voxel):
    c = genz_config(None)
    c.data.max_range, c.data.min_range, c.data.deskew = 5.0, 0.05, False
    c.mapping.voxel_size, c.mapping.map_cleanup_radius = voxel, 5.0
    c.adaptive_threshold.initial_threshold, c.adaptive_threshold.min_motion_th = 0.1, 0.005
    return GenZICP(c)


def run(odometry, clouds):
    """返回每帧估计的轴向位移（第一帧为 0；车头沿管轴出发，所以就是位姿的 x）。"""
    x = []
    for p in clouds:
        odometry.register_frame(p.astype(np.float64), np.zeros(0))
        x.append(odometry.last_pose[0, 3])
    return np.array(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--voxel', type=float, nargs='+', default=[0.03, 0.05, 0.1])
    ap.add_argument('--wheel-scale-error', type=float, default=0.03, help='模拟轮径标定/打滑误差')
    ap.add_argument('--plot', default='odometry.png')
    a = ap.parse_args()
    curves = {}
    print(f'{"场景":<10}{"方法":<22}{"终点估计/真值(m)":<20}{"终点误差(m)":<13}{"漂移":<8}{"最大误差(m)"}')
    for path in a.files:
        d = np.load(path)
        name = os.path.splitext(os.path.basename(path))[0]
        clouds = np.split(d['points'], np.cumsum(d['count'])[:-1])
        truth = d['gt'][:, 0] - d['gt'][0, 0]
        steps = np.r_[0, np.linalg.norm(np.diff(d['odom'][:, :2], axis=0), axis=1)]
        methods = {'轮式里程计': np.cumsum(steps),
                   f'轮式(+{a.wheel_scale_error:.0%}误差)': np.cumsum(steps) * (1 + a.wheel_scale_error)}
        for v in a.voxel:
            methods[f'KISS-ICP v={v}'] = run(make_kiss(v), clouds)
            methods[f'GenZ-ICP v={v}'] = run(make_genz(v), clouds)
        for m, x in methods.items():
            err = np.abs(x - truth)
            print(f'{name:<10}{m:<22}{x[-1]:6.2f} / {truth[-1]:.2f}      {err[-1]:8.3f}     '
                  f'{err[-1] / truth[-1]:6.1%}  {err.max():8.3f}', flush=True)
        curves[name] = (truth, methods)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(5 * len(curves), 4), squeeze=False)
    mid = a.voxel[len(a.voxel) // 2]
    for ax, (name, (truth, methods)) in zip(axes[0], curves.items()):
        ax.plot(truth, truth, 'k--', label='truth')
        for m, label in ((f'KISS-ICP v={mid}', 'KISS-ICP'), (f'GenZ-ICP v={mid}', 'GenZ-ICP')):
            ax.plot(truth, methods[m], label=label)
        ax.plot(truth, methods['轮式里程计'], label='wheel')
        ax.set(title=name, xlabel='true axial distance (m)', ylabel='estimated (m)')
        ax.legend()
    fig.tight_layout()
    fig.savefig(a.plot, dpi=130)


if __name__ == '__main__':
    main()
