#!/usr/bin/env python3
"""项目 B：读取真值、评测指标，并给出“不看图像”的参考基线。
用法: python3 gt.py Ground_truth_distances.csv
"""
import csv
import sys

import numpy as np


def load_gt(path):
    """返回 {'Pipe1': 每帧行进距离(米) 数组, ...}"""
    out = {}
    with open(path, newline='') as f:
        for row in csv.reader(f):
            if len(row) > 2 and row[1].startswith('Pipe'):
                out[row[1]] = np.array([float(x) for x in row[2:] if x.strip()])
    return out


def evaluate(estimate, truth, joint_spacing=None):
    """论文的两个指标: 平均绝对误差(米)；误差小于一个接头间距的时间占比(%)。"""
    err = np.abs(np.asarray(estimate) - truth)
    res = {'mae_m': round(float(err.mean()), 2), 'mae_pct_of_length': round(float(err.mean() / truth.max() * 100), 1)}
    if joint_spacing:
        res['time_under_threshold_pct'] = round(float((err < joint_spacing).mean() * 100), 1)
    return res


def from_joints(n_frames, joint_frames, spacing, manholes=None):
    """由检测结果推算位置：每过一个接头加 spacing；manholes={帧号: 已知距离} 用于纠偏。帧号从 0 开始。"""
    joints, manholes = set(joint_frames), manholes or {}
    pos, out = 0.0, np.zeros(n_frames)
    for i in range(n_frames):
        if i in manholes:
            pos = manholes[i]
        elif i in joints:
            pos += spacing
        out[i] = pos
    return out


def constant_speed(truth):
    """参考基线：知道起步帧和总长度，之后匀速。用了真值信息，只用来衡量指标有多难。"""
    start = int(np.argmax(truth > truth[0]))
    est = np.zeros(len(truth))
    est[start:] = np.linspace(0, truth[-1], len(truth) - start)
    return est


if __name__ == '__main__':
    for name, t in load_gt(sys.argv[1]).items():
        print(f'{name}: {len(t)} 帧, 总距离 {t[-1]} m, 起步帧 {int(np.argmax(t > t[0]))}, '
              f'匀速基线 {evaluate(constant_speed(t), t)}')
