"""激光里程计实验用的直管场景：smooth(光滑) / joints(周期性接头凹槽) / bumps(壁面凸起)。
管轴沿 x，轴高 z=R，管底 z=0，两端开口。
"""
import os

import numpy as np

from .gz_compat import convert
from .pipe_model import WORLD, write_stl


def radius_field(scene, x, theta, R, length, joint_spacing, groove_w, groove_d, seed):
    """返回 r(x, θ)。θ=0 在管底。"""
    r = np.full((len(x), len(theta)), R)
    if scene == 'joints':
        phase = np.abs((x % joint_spacing) - joint_spacing / 2)
        r[phase <= groove_w / 2 + 1e-9] += groove_d
    elif scene in ('bumps', 'rich'):
        # bumps: 稀疏小凸起（约占 2% 表面）; rich: 大而密的凸起，作为“算法应该能工作”的对照
        per_m, size, height = (6, (0.03, 0.07), (0.01, 0.03)) if scene == 'bumps' else (20, (0.06, 0.12), (0.03, 0.07))
        rng = np.random.default_rng(seed)
        for _ in range(int(per_m * length)):
            bx = rng.uniform(0, length)
            bt = rng.uniform(np.pi / 3, 5 * np.pi / 3)      # 避开管底，免得挡住车轮
            br, bh = rng.uniform(*size), rng.uniform(*height)
            arc = np.angle(np.exp(1j * (theta - bt))) * R
            d2 = ((x[:, None] - bx) ** 2 + arc[None] ** 2) / br ** 2
            r = np.minimum(r, R - bh * np.sqrt(np.clip(1 - d2, 0, None)))
    elif scene != 'smooth':
        raise ValueError(f'未知场景 {scene}')
    return r


def make_mesh(scene, diameter=0.6, length=16.0, joint_spacing=1.0, groove_w=0.03, groove_d=0.01,
              seed=1, n_theta=120):
    R = diameter / 2
    x = np.arange(0, length + 1e-9, {'bumps': 0.015, 'rich': 0.03}.get(scene, 0.05))
    if scene == 'joints':                                   # 在凹槽边缘加密，得到陡直的台阶
        centres = np.arange(joint_spacing / 2, length, joint_spacing)
        edges = [c + s * groove_w / 2 + e for c in centres for s in (-1, 1) for e in (-0.0015, 0.0015)]
        x = np.unique(np.r_[x, edges])
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    r = radius_field(scene, x, theta, R, length, joint_spacing, groove_w, groove_d, seed)
    V = np.stack([np.repeat(x[:, None], n_theta, 1), r * np.sin(theta), R - r * np.cos(theta)], -1)
    a, b = V[:-1], V[1:]
    a2, b2 = np.roll(a, -1, 1), np.roll(b, -1, 1)
    tri = np.concatenate([np.stack([a, b, b2], 2).reshape(-1, 3, 3),
                          np.stack([a, b2, a2], 2).reshape(-1, 3, 3)])
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = tri.mean(1)
    inward = np.stack([np.zeros(len(c)), -c[:, 1], R - c[:, 2]], 1)
    flip = (n * inward).sum(1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    n[flip] *= -1
    return tri, n


def build(scene, diameter, out_dir, joint_spacing=1.0, seed=1, rtf=0.0):
    os.makedirs(out_dir, exist_ok=True)
    tri, n = make_mesh(scene, diameter, joint_spacing=joint_spacing, seed=seed)
    stl = os.path.abspath(os.path.join(out_dir, 'pipe.stl'))
    write_stl(stl, tri, n)
    world = os.path.join(out_dir, 'pipe_world.sdf')
    with open(world, 'w') as f:
        f.write(convert(WORLD.format(stl=stl, visual=stl, pbr='', mu=0.9, rtf=rtf,
                                     engine=os.environ.get('PIPE_RENDER_ENGINE', 'ogre2'))))
    return world, len(tri)
