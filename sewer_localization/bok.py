#!/usr/bin/env python3
"""论文方法：特征词袋 + 圆拟合的接头检测（Edwards et al. 2023，SURF 换成 SIFT）。

  1. 训练: 接头帧里环带上的描述子做 K-means，得到“接头关键点”K。
  2. 每帧: 保留与 K 距离 <= beta 的特征；个数 >= gamma 时，圆心=点均值，半径=到圆心平均距离；
          圆心、半径离预期不超过 delta1、delta2 才算一次候选。
  3. 窗口: 最近 nw 帧内候选数 >= zeta 且圆心/半径方差小于阈值 → 认为看到接头；上升沿计一个接头。
参数只在前 28 m 上网格搜索，之后的数据只用于测试。

用法: python3 bok.py feats.npz [feats2.npz ...] --csv Ground_truth_distances.csv
feats 由 features.py 生成（按帧顺序给出）。
"""
import argparse
import itertools
import json

import cv2
import numpy as np

from gt import constant_speed, from_joints, load_gt


def load_features(paths):
    zs = [np.load(p) for p in paths]
    pts = np.concatenate([z['pts'] for z in zs])
    desc = np.concatenate([z['desc'] for z in zs]).astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-9
    count = np.concatenate([z['count'] for z in zs])
    return pts, desc, count


def train_keypoints(pts, desc, off, cfg, k, rings=None):
    """rings: label_joints.py 的输出 {帧号: [cx, cy, r]}；给了就只取离标注圆 6 像素内的特征。"""
    if rings:
        picked = []
        for f, (cx, cy, radius) in rings.items():
            j = np.arange(off[int(f)], off[int(f) + 1])
            d = np.linalg.norm(pts[j] - (cx, cy), axis=1)
            picked.append(j[np.abs(d - radius) < 6])
        idx = np.concatenate(picked)
    else:
        idx = np.concatenate([np.arange(off[f], off[f + 1]) for f in cfg['train_frames']])
        r = np.linalg.norm(pts[idx] - cfg['centre'], axis=1)
        idx = idx[np.abs(r - cfg['ring_radius']) < 25]
    cv2.setRNGSeed(0)
    idx = np.random.default_rng(0).choice(idx, min(5000, len(idx)), replace=False)
    return cv2.kmeans(desc[idx], k, None, (3, 50, 1e-4), 3, cv2.KMEANS_PP_CENTERS)[2]


def circles(pts, near, off, beta, gamma, cfg, d1, d2):
    """每帧返回 (是否候选, 圆心, 半径)。"""
    n = len(off) - 1
    ok, c, r = np.zeros(n, bool), np.zeros((n, 2)), np.zeros(n)
    for f in range(n):
        p = pts[off[f]:off[f + 1]][near[off[f]:off[f + 1]] <= beta]
        if len(p) >= gamma:
            c[f] = p.mean(0)
            r[f] = np.linalg.norm(p - c[f], axis=1).mean()
            ok[f] = (np.linalg.norm(c[f] - cfg['centre']) <= d1) and abs(r[f] - cfg['ring_radius']) <= d2
    return ok, c, r


def count_joints(ok, c, r, nw, zeta, eta):
    joints, state = [], False
    for f in range(nw - 1, len(ok)):
        w = np.arange(f - nw + 1, f + 1)[ok[f - nw + 1:f + 1]]
        now = len(w) >= zeta * nw and c[w].var(0).sum() <= eta ** 2 and r[w].var() <= eta ** 2
        if now and not state:
            joints.append(f)
        state = now
    return joints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('features', nargs='+')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--pipe', default='Pipe1')
    ap.add_argument('--config', default='pipe1_train.json')
    ap.add_argument('--spacing', type=float, default=2.55)
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--rings', help='label_joints.py 生成的标注文件（只用前 --split 米内的标注）')
    ap.add_argument('--split', type=float, default=28.0)
    ap.add_argument('--manholes', default='33.0,63.0', help='假设检查井检测完全正确时，纠偏用的已知位置(米)')
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    pts, desc, count = load_features(a.features)
    off = np.r_[0, np.cumsum(count)]
    truth = load_gt(a.csv)[a.pipe]
    n = min(len(truth), len(count))
    truth, off = truth[:n], off[:n + 1]
    split = int(np.searchsorted(truth, a.split))
    rings = None
    if a.rings:
        rings = {f: v for f, v in json.load(open(a.rings)).items() if int(f) < split}
        print(f'使用 {len(rings)} 个手工标注')
        v = np.median(np.array(list(rings.values())), axis=0)      # 预期圆心和半径取标注的中位数
        cfg['centre'], cfg['ring_radius'] = [float(v[0]), float(v[1])], float(v[2])
    C = train_keypoints(pts, desc, off, cfg, a.k, rings)
    near = np.sqrt(np.maximum(2 - 2 * (desc @ C.T), 0)).min(1)

    results = []
    for q, gamma in itertools.product((0.02, 0.08, 0.2, 0.4), (3, 6, 12, 20, 30)):
        beta = float(np.quantile(near[:off[split]], q))
        ok, c, r = circles(pts, near, off, beta, gamma, cfg, 40, 40)
        for nw, zeta, eta in itertools.product((5, 10, 25), (0.4, 0.7, 0.9), (10, 20, 40)):
            joints = count_joints(ok, c, r, nw, zeta, eta)
            est = from_joints(n, joints, a.spacing)
            train = np.abs(est[:split] - truth[:split]).mean()
            rel = np.abs((est[split:] - est[split]) - (truth[split:] - truth[split])).mean()
            results.append((float(train), float(rel), (q, gamma, nw, zeta, eta), joints))
    results.sort(key=lambda x: (x[0], x[2]))
    train, rel, par, joints = results[0]
    n_test = sum(1 for j in joints if j >= split)
    holes = {int(np.argmax(truth >= m)): m for m in map(float, a.manholes.split(','))}
    full = np.abs(from_joints(n, joints, a.spacing) - truth)
    fixed = np.abs(from_joints(n, joints, a.spacing, holes) - truth)
    allrel = [x[1] for x in results]
    print(f'按前 {a.split:g} m 选出的参数 (beta分位, gamma, nw, zeta, eta) = {par}')
    print(f'训练段 MAE {train:.2f} m')
    print(f'测试段 MAE {rel:.2f} m，检出 {n_test} 个接头（按间距应约 {(truth[-1] - a.split) / a.spacing:.0f} 个）')
    print(f'全程 MAE {full.mean():.2f} m；加“理想检查井纠偏”后 {fixed.mean():.2f} m')
    print(f'对照: 匀速基线全程 MAE {np.abs(constant_speed(truth) - truth).mean():.2f} m')
    print(f'{len(results)} 组参数的测试段 MAE: 最小 {min(allrel):.2f} 中位数 {np.median(allrel):.2f} 最大 {max(allrel):.2f}')


if __name__ == '__main__':
    main()
