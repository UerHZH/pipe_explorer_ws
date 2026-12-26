"""匀速直行并记录：每帧点云 + 同一时刻的真值、轮式里程计。结束后存 npz 并退出。"""
import math
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data as QOS
from sensor_msgs.msg import Imu, PointCloud2


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def rpy(q):
    return (math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x ** 2 + q.y ** 2)),
            math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x)))),
            math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))


def xyz(msg):
    """PointCloud2 -> (N, 3)，丢掉无回波的点。"""
    off = {f.name: f.offset for f in msg.fields}
    dt = np.dtype({'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3,
                   'offsets': [off['x'], off['y'], off['z']], 'itemsize': msg.point_step})
    a = np.frombuffer(bytes(msg.data), dt)
    p = np.stack([a['x'], a['y'], a['z']], 1)
    return p[np.isfinite(p).all(1)]


class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')
        p = lambda n, v: self.declare_parameter(n, v).value
        self.speed = p('speed', 0.15)
        self.distance = p('distance', 5.0)
        self.out = p('out', 'run.npz')
        self.settle = p('settle', 2.0)
        self.roll, self.yaw = 0.0, 0.0
        self.gt, self.odom = deque(maxlen=2000), deque(maxlen=2000)
        self.pending, self.frames = deque(), []
        self.t0 = self.x0 = None
        self.done = False
        self.create_subscription(PointCloud2, '/lidar/points', self.pending.append, 50)
        self.create_subscription(Odometry, '/ground_truth', lambda m: self.add(self.gt, m), 100)
        self.create_subscription(Odometry, '/odom', lambda m: self.add(self.odom, m), 100)
        self.create_subscription(Imu, '/imu', self.on_imu, QOS)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_timer(0.05, self.step)

    def on_imu(self, m):
        self.roll, _, self.yaw = rpy(m.orientation)

    def add(self, buf, m):
        p = m.pose.pose.position
        buf.append((stamp(m), p.x, p.y, p.z, rpy(m.pose.pose.orientation)[2]))

    @staticmethod
    def at(buf, t):
        a = np.array(buf)
        return np.array([np.interp(t, a[:, 0], a[:, k]) for k in range(1, 5)])

    def step(self):
        if self.done or not self.gt or not self.odom:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        self.t0 = now if self.t0 is None else self.t0
        cmd = Twist()
        if now - self.t0 > self.settle:                    # 先静置，让车落稳
            cmd.linear.x = self.speed
            cmd.angular.z = max(-0.8, min(0.8, -2.0 * self.yaw - 1.5 * self.roll))
        self.pub.publish(cmd)
        while self.pending and stamp(self.pending[0]) <= min(self.gt[-1][0], self.odom[-1][0]):
            msg = self.pending.popleft()
            t = stamp(msg)
            if t - self.t0 < self.settle:
                continue
            g, o = self.at(self.gt, t), self.at(self.odom, t)
            self.x0 = g[0] if self.x0 is None else self.x0
            self.frames.append((t, xyz(msg), g, o))
            if len(self.frames) % 50 == 0:
                self.get_logger().info(f'{len(self.frames)} 帧，行进 {g[0] - self.x0:.2f} m')
                self.save()
            if g[0] - self.x0 >= self.distance:
                self.pub.publish(Twist())
                self.save()
                self.done = True
                return

    def save(self):
        if not self.frames:
            return
        t, clouds, gt, odom = zip(*self.frames)
        np.savez_compressed(self.out, t=np.array(t), points=np.concatenate(clouds).astype(np.float32),
                            count=np.array([len(c) for c in clouds]), gt=np.array(gt), odom=np.array(odom))


def main():
    rclpy.init()
    node = Recorder()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        node.save()
