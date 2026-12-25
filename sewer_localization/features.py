#!/usr/bin/env python3
"""提取并缓存每帧的 SIFT 特征（论文用 SURF，这里用 OpenCV 自带的 SIFT 代替）。
掩码去掉画面中心（看不清接头的远处）、外圈暗角和叠加的距离文字。
用法: python3 features.py Pipe1.avi feats.npz [起始帧 结束帧]
"""
import sys

import cv2
import numpy as np

from prep import overlay_mask

CENTRE = (355, 270)


def roi_mask(shape, r_in=80, r_out=270):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r = np.hypot(xx - CENTRE[0], yy - CENTRE[1])
    m = overlay_mask(shape)
    m[(r < r_in) | (r > r_out)] = 0
    return m


def extract(video, start, end):
    cap = cv2.VideoCapture(video)
    sift = cv2.SIFT_create(nfeatures=400, contrastThreshold=0.01, edgeThreshold=20)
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
        kp, d = sift.detectAndCompute(g, mask)
        count.append(len(kp))
        if kp:
            pts.append(np.float32([k.pt for k in kp]))
            desc.append(np.uint8(np.clip(d, 0, 255)))
    return np.concatenate(pts), np.concatenate(desc), np.array(count)


if __name__ == '__main__':
    lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10 ** 9)
    p, d, n = extract(sys.argv[1], lo, hi)
    np.savez(sys.argv[2], pts=p, desc=d, count=n)
    print(f'{len(n)} 帧，平均每帧 {n.mean():.0f} 个特征')
