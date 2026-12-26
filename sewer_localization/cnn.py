#!/usr/bin/env python3
"""用小型卷积网络代替论文的接头检测（本仓库的改进，不是论文方法）。

每帧以接头圆心展开成极坐标图（行=半径，列=圆周角），网络对每个半径输出“有接头环”的概率；
接头环扩大到固定半径 r* 时计一次接头，距离 = 个数 × 间距。

  python3 cnn.py train Pipe1.avi rings_pipe1.json                 -> joint_cnn.pt
  python3 cnn.py eval  Pipe1.avi --csv Ground_truth_distances.csv --pipe Pipe1
训练和计数参数只用前 --split 米；需要 torch (pip install torch --index-url https://download.pytorch.org/whl/cpu)
"""
import argparse
import itertools
import json

import cv2
import numpy as np
import torch
from torch import nn

from gt import constant_speed, evaluate, from_joints, load_gt
from prep import overlay_mask

CENTRE = (329.0, 271.0)
RADII = np.arange(100, 341, 3.0)
ANGLES = np.radians(np.arange(0, 360, 4.0))


def unwrap(gray, centre=CENTRE):
    """极坐标展开。画面上的距离叠加字（就是答案）先涂掉。"""
    g = gray.copy()
    g[overlay_mask(g.shape) == 0] = int(g.mean())
    mx = np.float32(centre[0] + RADII[:, None] * np.cos(ANGLES)[None])
    my = np.float32(centre[1] - RADII[:, None] * np.sin(ANGLES)[None])
    return cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderValue=0)


def normalise(p):
    """每张图做径向局部对比度归一化。p: (N, R, A) float。"""
    mean = p.mean(dim=(1, 2), keepdim=True)
    local = nn.functional.avg_pool2d(p[:, None], (9, 1), 1, (4, 0), count_include_pad=False)[:, 0]
    return (p - local) / 20.0 + (p - mean) / 200.0


class RingNet(nn.Module):
    def __init__(self, c=12):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(1, c, (7, 3), padding=(3, 0)),
                                    nn.Conv2d(c, c, (5, 3), padding=(2, 0)),
                                    nn.Conv2d(c, c, (5, 3), padding=(2, 0))])
        self.head = nn.Sequential(nn.Conv1d(2 * c, c, 5, padding=2), nn.ReLU(), nn.Conv1d(c, 1, 5, padding=2))

    def forward(self, x):                       # x: (N, R, A)
        x = x[:, None]
        for conv in self.convs:
            x = nn.functional.pad(x, (1, 1, 0, 0), mode='circular')     # 圆周方向首尾相接
            x = nn.functional.max_pool2d(torch.relu(conv(x)), (1, 2))   # 只沿角度方向下采样
        x = torch.cat([x.mean(3), x.amax(3)], 1)
        return self.head(x)[:, 0]               # (N, R) logits


def read_frames(path, wanted=None):
    cap = cv2.VideoCapture(path)
    i = 0
    last = None if wanted is None else max(wanted)
    while last is None or i <= last:
        ok, img = cap.read()
        if not ok:
            break
        if wanted is None or i in wanted:
            yield i, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        i += 1


def interpolate_labels(rings):
    """同一接头相邻标注之间的帧按 1/r 线性插值（透视下 1/r 与距离成正比）。"""
    fr = sorted(rings)
    out = {f: rings[f] for f in fr}
    for a, b in zip(fr, fr[1:]):
        if b - a <= 8:
            for f in range(a + 1, b):
                w = (f - a) / (b - a)
                r = 1 / ((1 - w) / rings[a][2] + w / rings[b][2])
                out[f] = [(1 - w) * rings[a][0] + w * rings[b][0], (1 - w) * rings[a][1] + w * rings[b][1], r]
    return out


def make_samples(video, rings, jitter, rng):
    """每个标注帧做 jitter 次圆心抖动展开。返回 (图, 标签半径, 帧号)。"""
    X, R, F = [], [], []
    for f, g in read_frames(video, set(rings)):
        cx, cy, r = rings[f]
        for k in range(jitter):
            dx, dy = (0, 0) if k == 0 else rng.uniform(-14, 14, 2)
            X.append(unwrap(g, (CENTRE[0] + dx, CENTRE[1] + dy)))
            R.append(r)
            F.append(f)
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(R, dtype=torch.float32), np.array(F)


def augment(x, r, rng):
    n, nr, na = x.shape
    radii = torch.tensor(RADII, dtype=torch.float32)
    scale = torch.tensor(rng.uniform(0.75, 1.3, n), dtype=torch.float32)
    # 新图半径 ρ 处取原图半径 ρ/scale，于是标签半径变为 r*scale
    src = (radii[None] / scale[:, None] - radii[0]) / (radii[1] - radii[0])
    src = src.clamp(0, nr - 1)
    lo = src.floor().long().clamp(max=nr - 2)
    w = (src - lo)[..., None]
    idx = lo[..., None].expand(-1, -1, na)
    x = x.gather(1, idx) * (1 - w) + x.gather(1, idx + 1) * w
    shifts = rng.integers(0, na, n)
    x = torch.stack([torch.roll(x[i], int(shifts[i]), 1) for i in range(n)])
    gain = torch.tensor(rng.uniform(0.6, 1.4, (n, 1, 1)), dtype=torch.float32)
    x = x * gain + torch.randn_like(x) * 3
    return x, r * scale


def loss_fn(logits, r):
    d = (torch.tensor(RADII, dtype=torch.float32)[None] - r[:, None]).abs()
    target = (d <= 5).float()
    keep = ((d <= 5) | (d >= 15)).float()        # 中间地带不计分
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none',
                                                         pos_weight=torch.tensor(8.0))
    return (bce * keep).sum() / keep.sum()


def fit(X, R, epochs, seed=0, val=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = RingNet()
    opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(X))
        for i in range(0, len(X), 32):
            j = order[i:i + 32]
            x, r = augment(X[j], R[j], rng)
            opt.zero_grad()
            loss_fn(net(normalise(x)), r).backward()
            opt.step()
        sched.step()
        if val is not None and (ep + 1) % 5 == 0:
            print(f'  epoch {ep + 1}: 训练损失 {loss_fn(net(normalise(X)), R).item():.3f}  '
                  f'{ring_accuracy(net, *val)}')
    return net.eval()


@torch.no_grad()
def ring_accuracy(net, X, R):
    """最高概率半径与标注相差 12 像素以内的比例。"""
    p = torch.sigmoid(net.eval()(normalise(X)))
    peak = torch.tensor(RADII, dtype=torch.float32)[p.argmax(1)]
    return f'验证接头定位正确率 {((peak - R).abs() <= 12).float().mean().item():.0%} (中位误差 {(peak - R).abs().median().item():.0f}px)'


def train(a):
    rng = np.random.default_rng(0)
    rings = {int(f): v for f, v in json.load(open(a.rings)).items()}
    rings = interpolate_labels(rings)
    frames = sorted(rings)
    group, g = {}, 0
    for i, f in enumerate(frames):                 # 按接头分组，整组划分，避免相邻帧泄漏
        g += i > 0 and f - frames[i - 1] > 60
        group[f] = g
    print(f'{len(frames)} 帧标注（含插值），{g + 1} 个接头')
    tr = {f: v for f, v in rings.items() if group[f] % 3 != 2}
    va = {f: v for f, v in rings.items() if group[f] % 3 == 2}
    X, R, _ = make_samples(a.video, tr, 4, rng)
    Xv, Rv, _ = make_samples(a.video, va, 1, rng)
    print('先留出 1/3 接头做验证:')
    fit(X, R, a.epochs, val=(Xv, Rv))
    X, R, _ = make_samples(a.video, rings, 4, rng)
    print('再用全部标注训练最终模型')
    torch.save(fit(X, R, a.epochs).state_dict(), a.model)
    print('已保存', a.model)


@torch.no_grad()
def predict(video, model, limit=None):
    """返回 (帧数, 半径数) 的概率矩阵。"""
    net = RingNet()
    net.load_state_dict(torch.load(model, weights_only=True))
    net.eval()
    out, batch = [], []
    for i, g in read_frames(video):
        if limit and i >= limit:
            break
        batch.append(unwrap(g))
        if len(batch) == 64:
            out.append(torch.sigmoid(net(normalise(torch.tensor(np.array(batch), dtype=torch.float32)))))
            batch = []
    if batch:
        out.append(torch.sigmoid(net(normalise(torch.tensor(np.array(batch), dtype=torch.float32)))))
    return torch.cat(out).numpy()


def count(P, r_star, on, off, min_gap):
    """环在 r* 附近出现记一次；概率降到 off 以下后才允许记下一次。"""
    s = P[:, np.abs(RADII - r_star) <= 12].max(1)
    s = np.convolve(s, np.ones(3) / 3, 'same')
    joints, armed = [], True
    for f, v in enumerate(s):
        if armed and v >= on and (not joints or f - joints[-1] >= min_gap):
            joints.append(f)
            armed = False
        elif v <= off:
            armed = True
    return joints


def count_tracks(P, thr, max_gap, travel, min_gap, back=15.0, jump=30.0):
    """跟踪圆环：同一个环半径随靠近而增大，累计扩张超过 travel 像素才记一个接头（停车不会重复计数）。"""
    active, joints = [], []
    for f, row in enumerate(P):
        peaks = [i for i in np.flatnonzero(row >= thr) if row[i] == row[max(0, i - 4):i + 5].max()]
        active = [t for t in active if f - t['last'] <= max_gap]
        for r in RADII[peaks]:
            near = [t for t in active if -back <= r - t['r'] <= jump and t['last'] < f]
            if near:
                t = min(near, key=lambda t: abs(r - t['r']))
                t.update(r=r, last=f, lo=min(t['lo'], r), hi=max(t['hi'], r))
            else:
                t = {'r': r, 'last': f, 'lo': r, 'hi': r, 'done': False}
                active.append(t)
            if not t['done'] and t['hi'] - t['lo'] >= travel:
                t['done'] = True
                if not joints or f - joints[-1] >= min_gap:
                    joints.append(f)
    return joints


def estimate_centre(video, every=100):
    """不用真值的圆心估计：抽帧取中值图，取画面中央区域里最暗 2% 像素的重心（消失点）。

    适用于中心发黑的管道（如 Pipe2）。Pipe1 中心有强反光，用手工标注得到的默认圆心。
    """
    frames = [g for i, g in read_frames(video) if i % every == 0]
    med = cv2.GaussianBlur(np.median(np.array(frames), axis=0).astype(np.float32), (0, 0), 6)
    h, w = med.shape
    box = np.zeros(med.shape, bool)
    box[h // 4: 3 * h // 4 + 40, w // 4: 3 * w // 4] = True
    box &= overlay_mask(med.shape) > 0
    ys, xs = np.nonzero(box & (med <= np.quantile(med[box], 0.02)))
    return float(xs.mean()), float(ys.mean())


def run_frozen(a):
    """用冻结好的模型和计数参数处理一段没训练过的视频。"""
    truth = load_gt(a.csv)[a.pipe]
    centre = estimate_centre(a.video) if a.centre == 'auto' else CENTRE
    print(f'圆心 ({centre[0]:.0f}, {centre[1]:.0f})')
    par = json.load(open('count_params.json'))
    polar = np.array([unwrap(g, centre) for i, g in read_frames(a.video) if i < len(truth)], np.uint8)
    n = len(polar)
    truth = truth[:n]
    probs = []
    for seed in range(5):
        net = RingNet()
        net.load_state_dict(torch.load(f's{seed}.pt', weights_only=True))
        net.eval()
        with torch.no_grad():
            probs.append(torch.cat([torch.sigmoid(net(normalise(torch.tensor(polar[i:i + 128], dtype=torch.float32))))
                                    for i in range(0, n, 128)]).numpy())
    np.savez(a.pipe + '_frozen.npz', probs=np.array(probs), centre=centre)
    for name, P in [*((f'种子{i}', p) for i, p in enumerate(probs)), ('集成', np.mean(probs, 0))]:
        joints = count_tracks(P, **par)
        frames = ','.join(map(str, joints))
        print(f'{name}: 检出 {len(joints)} 个接头；帧号 {frames}')


def run_eval(a):
    truth = load_gt(a.csv)[a.pipe]
    P = predict(a.video, a.model, limit=len(truth))
    np.save(a.pipe + '_prob.npy', P)
    n = min(len(truth), len(P))
    truth, P = truth[:n], P[:n]
    split = int(np.searchsorted(truth, a.split))
    res = []
    for par in itertools.product((180, 210, 240, 270), (0.5, 0.7, 0.9), (0.1, 0.3), (10, 40, 70)):
        joints = count(P, *par)
        est = from_joints(n, joints, a.spacing)
        train_mae = np.abs(est[:split] - truth[:split]).mean()
        test_rel = np.abs((est[split:] - est[split]) - (truth[split:] - truth[split])).mean()
        res.append((float(train_mae), float(test_rel), par, joints))
    res.sort(key=lambda x: (x[0], x[2]))
    train_mae, test_rel, par, joints = res[0]
    est = from_joints(n, joints, a.spacing)
    holes = {int(np.argmax(truth >= float(m))): float(m) for m in a.manholes.split(',') if m}
    print(f'按前 {a.split:g} m 选出 (r*, on, off, min_gap) = {par}；训练段 MAE {train_mae:.2f} m')
    print(f'测试段 MAE {test_rel:.2f} m，检出 {sum(j >= split for j in joints)} 个接头'
          f'（应约 {(truth[-1] - a.split) / a.spacing:.0f} 个）')
    print('全程:', evaluate(est, truth, a.spacing))
    if holes:
        print('全程(加理想检查井纠偏):', evaluate(from_joints(n, joints, a.spacing, holes), truth, a.spacing))
    print('匀速基线全程:', evaluate(constant_speed(truth), truth, a.spacing))
    t = [r[1] for r in res]
    print(f'{len(res)} 组计数参数的测试段 MAE: 最小 {min(t):.2f} 中位数 {np.median(t):.2f} 最大 {max(t):.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'eval', 'frozen'])
    ap.add_argument('--centre', default='default', help="'auto' = 从视频估计圆心")
    ap.add_argument('video')
    ap.add_argument('rings', nargs='?')
    ap.add_argument('--model', default='joint_cnn.pt')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--csv')
    ap.add_argument('--pipe', default='Pipe1')
    ap.add_argument('--split', type=float, default=28.0, help='Pipe2/3 上没有训练时设 0 并用固定参数')
    ap.add_argument('--spacing', type=float, default=2.56)
    ap.add_argument('--manholes', default='33.0,63.0')
    a = ap.parse_args()
    {'train': train, 'eval': run_eval, 'frozen': run_frozen}[a.mode](a)


if __name__ == '__main__':
    main()
