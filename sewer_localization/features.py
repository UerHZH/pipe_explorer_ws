#!/usr/bin/env python3
"""提取并缓存每帧特征。默认 SIFT；加 --surf 用论文的 SURF（需要带 nonfree 的 OpenCV，见 build_surf.sh）。
掩码去掉画面中心（看不清接头的远处）、外圈暗角和叠加的距离文字。
用法: python3 features.py Pipe1.avi feats.npz [起始帧 结束帧] [--surf]
"""
import sys

import cv2
import numpy as np

from prep import overlay_mask

CENTRE = (329, 271)          # 由手工标注的接头环圆心中位数确定


def roi_mask(shape, r_in=80, r_out=300):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r = np.hypot(xx - CENTRE[0], yy - CENTRE[1])
    m = overlay_mask(shape)
    m[(r < r_in) | (r > r_out)] = 0
    return m


def make_detector(surf):
    if surf:
        return cv2.xfeatures2d.SURF_create(hessianThreshold=50)
    return cv2.SIFT_create(nfeatures=400, contrastThreshold=0.01, edgeThreshold=20)


def extract(video, start, end, surf=False):
    cap = cv2.VideoCapture(video)
    detector = make_detector(surf)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    mask, pts, desc, count = None, [], [], []
    for i in range(end):
        ok, img = cap.read()
        if not ok:
            break
        if i < start:
            continue
        g = clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        mask = roi_mask(g.shape) if mask is None else mask
        kp = detector.detect(g, mask)
        kp = sorted(kp, key=lambda k: -k.response)[:400]        # 每帧最多 400 个
        kp, d = detector.compute(g, kp) if kp else ([], None)
        count.append(len(kp))
        if kp:
            pts.append(np.float32([k.pt for k in kp]))
            desc.append(d.astype(np.float16))           # SURF 描述子有负值，不能存成 uint8
    return np.concatenate(pts), np.concatenate(desc), np.array(count)


if __name__ == '__main__':
    surf = '--surf' in sys.argv
    args = [a for a in sys.argv[1:] if a != '--surf']
    lo, hi = (int(args[2]), int(args[3])) if len(args) > 3 else (0, 10 ** 9)
    p, d, n = extract(args[0], lo, hi, surf)
    np.savez(args[1], pts=p, desc=d, count=n)
    print(f'{len(n)} 帧，平均每帧 {n.mean():.0f} 个特征')
