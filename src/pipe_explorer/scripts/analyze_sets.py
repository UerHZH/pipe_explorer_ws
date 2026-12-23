#!/usr/bin/env python3
"""离线分析 junction_experiment 采集的图像集。
用法: python3 analyze_sets.py data_dir [--threshold 0.23] [--highpass 10] [--lowpass 3]
数据库 = perfect 阶段 heading=0 的各节点；其余图像集作为查询。
开放集评测: “认出” = 最相似节点正确且得分>=阈值；“判新” = 把真节点从库里拿掉后最高分<阈值。
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pipe_explorer.vision import angle_diff, make_panorama, set_similarity  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('data_dir')
ap.add_argument('--threshold', type=float, default=0.23)
ap.add_argument('--crop', type=float, default=0.25)
ap.add_argument('--highpass', type=float, default=10.0)
ap.add_argument('--lowpass', type=float, default=3.0)
a = ap.parse_args()

sets = []
for f in sorted(glob.glob(os.path.join(a.data_dir, '*.npz'))):
    d = np.load(f)
    sets.append({'node': str(d['node']), 'phase': str(d['phase']), 'heading': float(d['heading']),
                 'pano': make_panorama(d['imgs'], d['angles'] if 'angles' in d else None,
                                       d['tilts'] if 'tilts' in d else None,
                                       highpass=a.highpass, lowpass=a.lowpass, crop_bottom=a.crop)})
db = {s['node']: s for s in sets if s['phase'] == 'perfect' and abs(s['heading']) < 1e-6}
print(f'数据库节点: {sorted(db)}；图像集共 {len(sets)} 组')

rows = {}
for s in sets:
    if s is db.get(s['node']):
        continue
    sc = {n: set_similarity(s['pano'], r['pano']) for n, r in db.items()}
    n = s['node']
    top = max(sc, key=lambda m: sc[m]['score'])
    gt = angle_diff(s['heading'], db[n]['heading'])
    rows.setdefault(s['phase'], []).append({
        'top_ok': top == n, 'known': sc[n]['score'],
        'other': max(v['score'] for m, v in sc.items() if m != n),
        'rot': abs(math.degrees(angle_diff(sc[n]['rel_angle'], gt)))})

result, t = {}, a.threshold
for phase, v in rows.items():
    res = {'queries': len(v),
           'nearest_neighbour_correct': sum(r['top_ok'] for r in v),
           'recognised_at_threshold': sum(r['top_ok'] and r['known'] >= t for r in v),
           'new_rejected_at_threshold': sum(r['other'] < t for r in v),
           'known_mean': round(float(np.mean([r['known'] for r in v])), 3),
           'best_other_mean': round(float(np.mean([r['other'] for r in v])), 3),
           'rot_err_median_deg': round(float(np.median([r['rot'] for r in v])), 1)}
    result[phase] = res
    print(phase, json.dumps(res))
with open(os.path.join(a.data_dir, 'analysis.json'), 'w') as f:
    json.dump({'threshold': t, 'phases': result}, f, indent=1)
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(rows), figsize=(5 * len(rows), 3.2), squeeze=False)
    for ax, (phase, v) in zip(axes[0], rows.items()):
        ax.hist([r['other'] for r in v], bins=np.linspace(0, 1, 41), alpha=.6, label='best wrong node')
        ax.hist([r['known'] for r in v], bins=np.linspace(0, 1, 41), alpha=.6, label='correct node')
        ax.axvline(t, color='k', ls='--')
        ax.set(title=phase, xlabel='similarity')
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.data_dir, 'similarity_hist.png'), dpi=130)
except ImportError:
    pass
