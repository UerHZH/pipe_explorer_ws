#!/usr/bin/env python3
"""项目 B 预处理：读画面上的拖缆距离、生成遮挡掩码、把管壁按距离展开。
用法: python3 prep.py Pipe1.avi [Ground_truth_distances.csv Pipe1]
输出: <名字>_distance.npy（每帧距离）和 <名字>_unrolled.png（管壁展开图，接头是竖线）
需要同目录下的 osd_templates.npz（按 720x576 的叠加字体制作）。
"""
import csv
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OSD_BOX = (240, 500, 140, 30)     # x, y, 宽, 高：距离叠加字区域。任何算法输入前都必须遮掉


def overlay_mask(shape):
    """1=可用像素。检测接头/特征时传给 SIFT 等，避免读到叠加的距离（即答案）。"""
    m = np.full(shape[:2], 255, np.uint8)
    x, y, w, h = OSD_BOX
    m[y - 4:y + h, x:x + w] = 0
    return m


def read_video(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cap.release()


def read_distance(path):
    t = np.load(os.path.join(HERE, 'osd_templates.npz'))
    T, lab = t['T'], t['labels']
    vals = []
    for g in read_video(path):
        roi = g[500:524, 276:382].astype(np.float32)
        b = roi < 0.55 * np.percentile(roi, 75)
        digits = []
        for a, z in ((32, 45), (46, 59), (75, 88)):          # 十位、个位、小数位
            p = b[2:20, a:z]
            digits.append(0 if p.sum() < 6 else int(lab[(p[None] != T).sum((1, 2)).argmin()]))
        vals.append(10 * digits[0] + digits[1] + 0.1 * digits[2])
    v = np.array(vals)
    med = np.array([np.median(v[max(0, i - 12):i + 13]) for i in range(len(v))])   # 去掉个别误读
    return np.maximum.accumulate(np.round(med, 1))


def unroll(path, dist, centre=(355, 270), radius=170, step=0.02):
    """在管道消失点周围取上半圆一圈像素，按行进距离重采样。横轴=距离，纵轴=圆周角。"""
    change = np.r_[0, np.where(np.diff(dist) > 0)[0] + 1]
    fine = np.interp(np.arange(len(dist)), change, dist[change])      # 0.1 m 台阶内插值
    ang = np.radians(np.linspace(10, 170, 240))
    mx = np.float32(centre[0] + radius * np.cos(ang))[None]
    my = np.float32(centre[1] - radius * np.sin(ang))[None]
    rows = np.array([cv2.remap(g.astype(np.float32), mx, my, cv2.INTER_LINEAR)[0]
                     for g, _ in zip(read_video(path), fine)])
    keep = np.r_[True, np.diff(fine) > 1e-9]                          # 停车帧只留一份
    grid = np.arange(0, fine[-1], step)
    U = np.stack([np.interp(grid, fine[keep], rows[keep, k]) for k in range(rows.shape[1])])
    U = U.astype(np.float32)
    return U - cv2.GaussianBlur(U, (0, 0), sigmaX=12, sigmaY=0.1), grid


def joint_spacing(high, step=0.02):
    """展开图沿距离方向的自相关，在 0.5-5 m 内找主峰。"""
    p = np.abs(high).mean(0)
    p = p - cv2.GaussianBlur(p[None], (0, 0), sigmaX=60)[0]
    p -= p.mean()
    ac = np.correlate(p, p, 'full')[len(p) - 1:]
    cand = [i for i in range(int(0.5 / step), int(5 / step)) if ac[i] == ac[i - 7:i + 8].max()]
    return max(cand, key=lambda i: ac[i]) * step


def main():
    path = sys.argv[1]
    name = os.path.splitext(os.path.basename(path))[0]
    dist = read_distance(path)
    np.save(f'{name}_distance.npy', dist)
    print(f'{len(dist)} 帧，距离 {dist[0]} -> {dist[-1]} m')
    if len(sys.argv) > 3:
        with open(sys.argv[2], newline='') as f:
            row = next(r for r in csv.reader(f) if len(r) > 1 and r[1] == sys.argv[3])
        gt = np.array([float(x) for x in row[2:] if x.strip()])
        n = min(len(gt), len(dist))
        print(f'与 CSV 逐帧比较（前 {n} 帧）平均差 {np.abs(dist[:n] - gt[:n]).mean():.4f} m')
    high, grid = unroll(path, dist)
    img = np.clip(128 + high * 5, 0, 255).astype(np.uint8)
    w = int(21 / 0.02)                                                # 每行 21 m
    strips = [np.pad(img[:, i:i + w], ((0, 8), (0, w - img[:, i:i + w].shape[1])), constant_values=255)
              for i in range(0, img.shape[1], w)]
    cv2.imwrite(f'{name}_unrolled.png', np.vstack(strips))
    print(f'估计接头间距 {joint_spacing(high):.2f} m；展开图 {name}_unrolled.png')


if __name__ == '__main__':
    main()
