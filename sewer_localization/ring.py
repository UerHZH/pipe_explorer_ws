#!/usr/bin/env python3
"""接头检测基线（本仓库自己的方法，不在论文里）：固定半径处的“环状边缘”。
接头是绕消失点的一圈，在极坐标图里是一条横线；对所有圆周角取中位数可压掉杂乱纹理。
每经过一个接头，窗口内的环边缘强度出现一次峰值。不需要训练，不读画面上的距离。
用法: python3 ring.py Pipe1.avi --spacing 2.5 [--csv Ground_truth_distances.csv --pipe Pipe1]
"""
import argparse

import cv2
import numpy as np

from gt import evaluate, from_joints, load_gt
from prep import read_video

CENTRE = (355, 270)


def ring_signal(path, centre=CENTRE, r_lo=155, r_hi=185):
    """返回 (每帧环边缘强度, 每帧与上一帧的差异)。只看上半圆，避开水面和叠加文字。"""
    ang = np.radians(np.linspace(10, 170, 90))
    rad = np.arange(r_lo - 8, r_hi + 9, 2.0)
    mx = np.float32(centre[0] + rad[:, None] * np.cos(ang)[None])
    my = np.float32(centre[1] - rad[:, None] * np.sin(ang)[None])
    sig, motion, prev = [], [], None
    for g in read_video(path):
        polar = cv2.remap(g, mx, my, cv2.INTER_LINEAR).astype(np.float32)
        polar = cv2.GaussianBlur(polar, (1, 5), 0, sigmaY=1.2)
        d = polar[2:] - polar[:-2]                                   # 径向梯度
        d /= polar[1:-1] + 20.0                                      # 归一化亮度
        sig.append(np.abs(np.median(d, axis=1)).max())
        small = cv2.resize(g, (90, 72)).astype(np.float32)
        motion.append(0.0 if prev is None else np.abs(small - prev).mean())
        prev = small
    return np.array(sig), np.array(motion)


def detect(sig, motion, min_prominence, min_gap=40, still=1.2):
    """峰值检测。静止帧（画面几乎不变）不参与，避免停车时重复计数。返回帧号列表。"""
    moving = np.where(np.convolve(motion, np.ones(9) / 9, 'same') > still)[0]
    s = np.convolve(sig[moving], np.ones(5) / 5, 'same')
    peaks = []
    for i in range(len(s)):
        lo, hi = max(0, i - min_gap), min(len(s), i + min_gap + 1)
        if s[i] < s[lo:hi].max():
            continue
        prominence = s[i] - max(s[lo:i + 1].min(), s[i:hi].min())
        if prominence >= min_prominence and (not peaks or i - peaks[-1] >= min_gap):
            peaks.append(i)
    return [int(moving[i]) for i in peaks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--spacing', type=float, required=True, help='接头间距(米)')
    ap.add_argument('--prominence', type=float, default=0.02)
    ap.add_argument('--csv')
    ap.add_argument('--pipe')
    a = ap.parse_args()
    sig, motion = ring_signal(a.video)
    joints = detect(sig, motion, a.prominence)
    est = from_joints(len(sig), joints, a.spacing)
    print(f'检测到 {len(joints)} 个接头，估计总距离 {est[-1]:.1f} m')
    if a.csv:
        truth = load_gt(a.csv)[a.pipe]
        print('与真值比较:', evaluate(est[:len(truth)], truth, a.spacing))


if __name__ == '__main__':
    main()
