#!/usr/bin/env python3
"""手工标注接头环（需要图形界面；用系统自带的 python3-opencv，不要用无界面版）。

用法: python3 label_joints.py Pipe1.avi rings_pipe1.json
      python3 label_joints.py Pipe2.avi rings_pipe2.json --start 0 --end 3000 --step 40
操作: 左键沿“最清楚的那一圈接头”点 5 个以上的点 -> 自动拟合出圆
      空格=保存并下一张   e=切换增强/原图   r=重点   n=这张没有接头，跳过   a/d=前后挪 5 帧   q=退出
不给 --start/--end 时，只在 Pipe1 训练段（前 28 m）的接头帧里抽取。
"""
import argparse
import json
import os

import cv2
import numpy as np


def fit_circle(points):
    """最小二乘拟合圆，返回 (cx, cy, r)。"""
    p = np.asarray(points, float)
    A = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(1)
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(cx), float(cy), float(np.sqrt(c + cx ** 2 + cy ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('out')
    ap.add_argument('--start', type=int)
    ap.add_argument('--end', type=int)
    ap.add_argument('--step', type=int, default=40)
    a = ap.parse_args()
    if a.start is None:
        cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pipe1_train.json')
        frames = json.load(open(cfg))['train_frames'][::5]
    else:
        frames = list(range(a.start, a.end, a.step))
    rings = json.load(open(a.out)) if os.path.exists(a.out) else {}
    cap = cv2.VideoCapture(a.video)
    points = []
    cv2.namedWindow('label', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('label', lambda e, x, y, *_: points.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    i, shift, enhance = 0, 0, True
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    while i < len(frames):
        f = max(0, frames[i] + shift)
        if shift == 0 and str(f) in rings:        # 已标过的跳过，支持中途退出后继续
            i += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        points.clear()
        sharp = cv2.cvtColor(clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)
        while True:
            view = (sharp if enhance else img).copy()
            for p in points:
                cv2.circle(view, p, 3, (0, 255, 0), -1)
            circle = fit_circle(points) if len(points) >= 5 else None
            if circle:
                cv2.circle(view, (round(circle[0]), round(circle[1])), round(circle[2]), (0, 255, 255), 1)
            cv2.putText(view, f'{i + 1}/{len(frames)} frame {f}  saved {len(rings)}', (10, 30), 0, 0.7, (0, 255, 255), 2)
            cv2.imshow('label', view)
            key = cv2.waitKey(30) & 0xFF
            if key == ord(' ') and circle:
                rings[str(f)] = [round(v, 1) for v in circle]
                with open(a.out, 'w') as out:
                    json.dump(rings, out)
                i, shift = i + 1, 0
                break
            if key == ord('e'):
                enhance = not enhance
            if key == ord('r'):
                points.clear()
            if key == ord('n'):
                i, shift = i + 1, 0
                break
            if key in (ord('a'), ord('d')):
                shift += 5 if key == ord('d') else -5
                break
            if key == ord('q'):
                cv2.destroyAllWindows()
                return
    cv2.destroyAllWindows()
    print(f'完成，共 {len(rings)} 个标注，保存在 {a.out}')


if __name__ == '__main__':
    main()
