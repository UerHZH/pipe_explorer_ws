#!/usr/bin/env python3
"""画一次实验的 ToF 读数和真值路口区间: python3 plot_log.py logs/run.csv"""
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(sys.argv[1])))
t = [float(r['t']) for r in rows]
fig, ax = plt.subplots(figsize=(14, 4))
for k in ('front', 'left', 'right'):
    ax.plot(t, [min(float(r[k]), 0.6) for r in rows], label=k, lw=1)
for ti, r in zip(t, rows):
    if r['label'] != 'PIPE':
        ax.axvspan(ti, ti + 0.1, color='orange', alpha=0.15, lw=0)
ax.set(xlabel='time (s)', ylabel='range (m, clipped at 0.6)', title='orange = junction ahead')
ax.legend()
out = sys.argv[1].rsplit('.', 1)[0] + '.png'
fig.tight_layout()
fig.savefig(out, dpi=130)
print(out)
