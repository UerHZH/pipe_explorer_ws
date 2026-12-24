"""管网 JSON -> 内壁网格 (STL) + Gazebo world。管轴高度 z=R，管底 z=0。"""
import argparse
import json
import os
import struct

import numpy as np
from skimage.measure import marching_cubes

from .gz_compat import convert


def load_network(path):
    with open(path) as f:
        net = json.load(f)
    net['nodes'] = {k: np.array(v, float) for k, v in net['nodes'].items()}
    return net


def sdf(net, R, X, Y, Z):
    """有符号距离场：<0 为管内空气。取所有圆柱和弯头球的并集。"""
    d = np.full(X.shape, 1e3, np.float32)
    degree = {k: 0 for k in net['nodes']}
    for a, b in net['pipes']:
        degree[a] += 1
        degree[b] += 1
        p, q = net['nodes'][a], net['nodes'][b]
        length = np.linalg.norm(q - p)
        u = (q - p) / length
        t = (X - p[0]) * u[0] + (Y - p[1]) * u[1]
        lateral = -(X - p[0]) * u[1] + (Y - p[1]) * u[0]
        radial = np.sqrt(lateral ** 2 + (Z - R) ** 2) - R
        d = np.minimum(d, np.maximum(radial, np.maximum(-t, t - length)))
    for k, n in degree.items():
        if n >= 2:
            p = net['nodes'][k]
            d = np.minimum(d, np.sqrt((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - R) ** 2) - R)
    return d


def make_mesh(net, R, voxel=0.005, cut=1.4):
    pts = np.array(list(net['nodes'].values()))
    lo = np.array([*(pts.min(0) - R - 3 * voxel), -3 * voxel])
    hi = np.array([*(pts.max(0) + R + 3 * voxel), 2 * R + 3 * voxel])
    axes = [np.arange(lo[i], hi[i], voxel, dtype=np.float32) for i in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing='ij')
    verts, faces, _, _ = marching_cubes(sdf(net, R, X, Y, Z), 0.0, spacing=(voxel,) * 3)
    tri = (verts + lo)[faces]
    if cut:  # 切掉管顶，方便在 GUI 里观察（高于传感器视场，不影响读数）
        tri = tri[tri[:, :, 2].mean(1) < cut * R]
    # 让法向指向管内，否则渲染型激光雷达看不到内壁
    c = tri.mean(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    probe = c + n * voxel
    outward = sdf(net, R, probe[:, 0], probe[:, 1], probe[:, 2]) > sdf(
        net, R, c[:, 0], c[:, 1], c[:, 2])
    tri[outward] = tri[outward][:, [0, 2, 1]]
    n[outward] *= -1
    return tri, n


def write_stl(path, tri, normals):
    rec = np.zeros(len(tri), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec['n'], rec['v'] = normals, tri
    with open(path, 'wb') as f:
        f.write(bytes(80) + struct.pack('<I', len(tri)) + rec.tobytes())


def make_texture(path, size=2048, seed=7):
    """可无缝平铺的灰度随机纹理：多尺度斑块 + 细颗粒，对应论文里给每个路口贴不同灰度纹理的假设。"""
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    t = np.zeros((size, size), np.float32)
    for sigma, amp in ((40, 1.0), (14, 0.9), (5, 0.6), (1.5, 0.3)):
        n = gaussian_filter(rng.standard_normal((size, size)).astype(np.float32), sigma, mode='wrap')
        t += amp * n / n.std()
    t = (t - t.min()) / (t.max() - t.min())
    Image.fromarray((40 + 180 * t).astype(np.uint8)).save(path)


def write_textured_obj(path, net, R, tri, normals, tile=0.5, seed=3):
    """按“离三角形最近的管段”做圆柱展开贴图：u=沿管长度, v=绕管周长；各管段随机偏移。"""
    rng = np.random.default_rng(seed)
    segs = []
    for a, b in net['pipes']:
        p, q = net['nodes'][a], net['nodes'][b]
        L = np.linalg.norm(q - p)
        segs.append((p, (q - p) / L, L, rng.uniform(0, 1, 2)))
    c = tri.mean(1)
    dist = []
    for p, u, L, _ in segs:
        t = (c[:, 0] - p[0]) * u[0] + (c[:, 1] - p[1]) * u[1]
        lat = -(c[:, 0] - p[0]) * u[1] + (c[:, 1] - p[1]) * u[0]
        dist.append(np.maximum(np.sqrt(lat ** 2 + (c[:, 2] - R) ** 2) - R,
                               np.maximum(-t, t - L)))
    owner = np.argmin(np.array(dist), axis=0)
    uv = np.zeros((len(tri), 3, 2), np.float32)
    for k, (p, u, L, off) in enumerate(segs):
        m = owner == k
        if not m.any():
            continue
        v = tri[m]
        t = (v[..., 0] - p[0]) * u[0] + (v[..., 1] - p[1]) * u[1]
        lat = -(v[..., 0] - p[0]) * u[1] + (v[..., 1] - p[1]) * u[0]
        th = np.arctan2(lat, -(v[..., 2] - R))
        thc = th.mean(1, keepdims=True)
        th = thc + np.arctan2(np.sin(th - thc), np.cos(th - thc))   # 处理 ±π 接缝
        uv[m, :, 0] = t / tile + off[0]
        uv[m, :, 1] = th * R / tile + off[1]
        cap = m & (np.abs(normals @ np.array([u[0], u[1], 0.0])) > 0.85)   # 死端端面
        if cap.any():
            vc = tri[cap]
            latc = -(vc[..., 0] - p[0]) * u[1] + (vc[..., 1] - p[1]) * u[0]
            uv[cap, :, 0] = latc / tile + off[0]
            uv[cap, :, 1] = (vc[..., 2] - R) / tile + off[1]
    with open(path, 'w') as f:
        f.write('mtllib pipe.mtl\nusemtl pipe\n')
        np.savetxt(f, tri.reshape(-1, 3), 'v %.5f %.5f %.5f')
        np.savetxt(f, uv.reshape(-1, 2), 'vt %.5f %.5f')
        np.savetxt(f, np.repeat(normals, 3, axis=0), 'vn %.4f %.4f %.4f')
        idx = np.arange(1, 3 * len(tri) + 1).reshape(-1, 3)
        for i, j, k in idx:
            f.write(f'f {i}/{i}/{i} {j}/{j}/{j} {k}/{k}/{k}\n')
    with open(os.path.join(os.path.dirname(path), 'pipe.mtl'), 'w') as f:
        f.write('newmtl pipe\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd texture.png\n')


WORLD = """<?xml version="1.0"?>
<sdf version="1.9">
<world name="pipe_world">
  <physics name="p" type="ignored"><max_step_size>0.002</max_step_size>
    <real_time_factor>{rtf}</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
    <render_engine>{engine}</render_engine></plugin>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <light type="directional" name="light_down"><cast_shadows>false</cast_shadows>
    <direction>-0.3 0.2 -1</direction><diffuse>0.8 0.8 0.8 1</diffuse></light>
  <light type="directional" name="light_up"><cast_shadows>false</cast_shadows>
    <direction>0.3 -0.2 1</direction><diffuse>0.5 0.5 0.5 1</diffuse></light>
  <model name="pipe"><static>true</static><link name="link">
    <collision name="c"><geometry><mesh><uri>file://{stl}</uri></mesh></geometry>
      <surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface></collision>
    <visual name="v"><geometry><mesh><uri>file://{visual}</uri></mesh></geometry>
      <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>
        <double_sided>true</double_sided>{pbr}</material></visual>
  </link></model>
</world>
</sdf>
"""


def build(network, diameter, out_dir, mu=0.9, rtf=1.0, textured=True, open_top=False):
    os.makedirs(out_dir, exist_ok=True)
    net = load_network(network)
    tri, n = make_mesh(net, diameter / 2, cut=1.4 if open_top else None)
    stl = os.path.abspath(os.path.join(out_dir, 'pipe.stl'))
    world = os.path.join(out_dir, 'pipe_world.sdf')
    write_stl(stl, tri, n)
    visual, pbr = stl, ''
    if textured:
        visual = os.path.abspath(os.path.join(out_dir, 'pipe.obj'))
        tex = os.path.abspath(os.path.join(out_dir, 'texture.png'))
        make_texture(tex)
        write_textured_obj(visual, net, diameter / 2, tri, n)
        pbr = (f'<pbr><metal><albedo_map>file://{tex}</albedo_map>'
               '<roughness>1.0</roughness><metalness>0.0</metalness></metal></pbr>')
    with open(world, 'w') as f:
        f.write(convert(WORLD.format(stl=stl, visual=visual, pbr=pbr, mu=mu, rtf=rtf,
                                     engine=os.environ.get('PIPE_RENDER_ENGINE', 'ogre2'))))
    return world, stl, len(tri)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('network')
    ap.add_argument('--diameter', type=float, default=0.15)
    ap.add_argument('--out', default='/tmp/pipe')
    a = ap.parse_args()
    world, stl, count = build(a.network, a.diameter, a.out)
    print(f'{world}\n{stl}  ({count} triangles)')


if __name__ == '__main__':
    main()
