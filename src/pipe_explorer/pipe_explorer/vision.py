"""路口图像集 -> 360° 全景 -> 循环互相关。不依赖 ROS。

步骤: 灰度 -> 柱面展开（相机绕轴转动 = 水平平移）-> 按云台角度拼成 360° 全景
      -> 带通滤波（去光照和细噪声）-> 归一化；比较时在水平方向做循环 NCC（FFT）。
机器人朝向任意时都能连续对齐，相似度最大处的平移量就是相对朝向。
"""
import math

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

HFOV = math.pi / 2
def make_panorama(images, angles=None, tilts=None, hfov=HFOV, highpass=10.0, lowpass=3.0,
                  crop_bottom=0.25, downsample=4):
    """把一圈图像投影到“水平的”360° 柱面全景上。

    images: 原始图像列表
    angles: 各图拍摄时云台角（弧度，逆时针为正），默认等间隔
    tilts:  各图拍摄时 IMU 的 (roll, pitch)，用于消除车身倾斜；默认水平
    返回单位范数二维数组（行=高度，列=方位角，列号增大=顺时针）。
    """
    n = len(images)
    angles = [k * 2 * math.pi / n for k in range(n)] if angles is None else angles
    tilts = [(0.0, 0.0)] * n if tilts is None else tilts
    height, width = images[0].shape[:2]
    f = (width / 2) / math.tan(hfov / 2)
    s = width / hfov                                   # 全景每弧度像素数
    rows, cols = int(height * (1 - crop_bottom)), int(round(2 * math.pi * s))
    az = -np.arange(cols) / s                          # 每列的方位角（逆时针为正）
    up = -(np.arange(rows) - (height - 1) / 2) / s     # 每行的高度（单位圆柱上）
    AZ, UP = np.meshgrid(az, up)
    ray = np.stack([np.cos(AZ), np.sin(AZ), UP])       # 水平坐标系下的视线
    acc = np.zeros((rows, cols), np.float32)
    weight = np.zeros((rows, cols), np.float32)
    for img, pan, (roll, pitch) in zip(images, angles, tilts):
        g = img.astype(np.float32)
        if g.ndim == 3:
            g = g @ np.array([0.299, 0.587, 0.114], np.float32)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        c, sn = math.cos(pan), math.sin(pan)
        body = np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])   # Ry*Rx
        cam = body @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])                        # 再乘云台 Rz
        x, y, z = np.tensordot(cam.T, ray, axes=1)     # 变到相机坐标系
        front = x > 0.3
        xs = np.where(front, x, 1.0)
        u = (width - 1) / 2 - f * y / xs
        v = (height - 1) / 2 - f * z / xs
        # 相机画面最下面 20% 可能拍到车身，丢掉
        valid = front & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= 0.8 * (height - 1))
        if not valid.any():
            continue
        sample = map_coordinates(g, [v[valid], u[valid]], order=1)
        off = np.arctan2(y[valid], x[valid])
        w = np.clip(1 - 0.95 * np.abs(off) / (hfov / 2), 0.05, 1).astype(np.float32)
        acc[valid] += sample * w
        weight[valid] += w
    mask = weight > 0.04
    g = np.where(mask, acc / np.maximum(weight, 1e-6), 0)
    m = mask.astype(np.float32)
    modes = ('nearest', 'wrap')                        # 竖直方向不循环，水平方向 360° 循环

    def blur(a, sigma):
        return gaussian_filter(a * m, sigma, mode=modes) / (gaussian_filter(m, sigma, mode=modes) + 1e-6)

    if lowpass:
        g = blur(g, lowpass)
    if highpass:
        g = g - blur(g, highpass)
    mask = binary_erosion(mask, iterations=3, border_value=1)
    g, mask = g[::downsample, ::downsample], mask[::downsample, ::downsample]
    g = np.where(mask, g, 0)
    g[mask] -= g[mask].mean()
    return (g / (np.linalg.norm(g) + 1e-9)).astype(np.float32)


def set_similarity(cur, ref, max_dy=2):
    """两幅全景的最大循环 NCC。返回 score 和 rel_angle(当前朝向 - 参考朝向, 弧度)。"""
    h, w = cur.shape
    fa, fb = np.fft.rfft(cur, axis=1), np.fft.rfft(ref, axis=1)
    best, shift = -1.0, 0
    for d in range(-max_dy, max_dy + 1):
        x, y = (fa[d:], fb[:h - d]) if d >= 0 else (fa[:h + d], fb[-d:])
        c = np.fft.irfft((x * np.conj(y)).sum(0), n=w)
        i = int(np.argmax(c))
        if c[i] > best:
            best, shift = float(c[i]), i
    rel = shift / w * 2 * math.pi
    return {'score': best, 'rel_angle': math.atan2(math.sin(rel), math.cos(rel))}


def angle_diff(a, b):
    d = a - b
    return math.atan2(math.sin(d), math.cos(d))
