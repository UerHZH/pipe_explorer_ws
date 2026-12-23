"""评测 + 数据采集：用真值打路口标签、统计覆盖率，写 CSV。"""
import csv
import math
import os

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data as QOS
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, String

from .pipe_model import load_network


def quat_rpy(q):
    return (math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x ** 2 + q.y ** 2)),
            math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x)))),
            math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))


class Monitor(Node):
    def __init__(self):
        super().__init__('monitor')
        p = lambda n, v: self.declare_parameter(n, v).value
        self.net = load_network(p('network', ''))
        self.timeout = p('timeout', 300.0)
        out = p('log_dir', 'logs')
        self.trial = p('trial', 'run')
        os.makedirs(out, exist_ok=True)
        self.results = os.path.join(out, 'results.csv')
        self.file = open(os.path.join(out, f'{self.trial}.csv'), 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['t', 'front', 'left', 'right', 'roll', 'pitch', 'yaw', 'odom_v',
                              'odom_w', 'gt_x', 'gt_y', 'state', 'label'])
        self.adj = {k: [] for k in self.net['nodes']}
        for a, b in self.net['pipes']:
            self.adj[a].append(b)
            self.adj[b].append(a)
        # 每段管子沿轴线每 5 cm 设一个检查点
        self.checkpoints = []
        for a, b in self.net['pipes']:
            pa, pb = self.net['nodes'][a], self.net['nodes'][b]
            length = np.linalg.norm(pb - pa)
            for t in np.arange(0.12, length - 0.119, 0.05):
                self.checkpoints.append(pa + (pb - pa) * t / length)
        self.visited = [False] * len(self.checkpoints)
        self.r, self.imu, self.odom, self.gt, self.state = {}, None, None, None, ''
        self.t0, self.finished = None, False

        for k in ('front', 'left', 'right'):
            self.create_subscription(LaserScan, f'/tof/{k}', lambda m, k=k: self.on_scan(k, m), QOS)
        self.create_subscription(Imu, '/imu', lambda m: setattr(self, 'imu', m), QOS)
        self.create_subscription(Odometry, '/odom', lambda m: setattr(self, 'odom', m), 10)
        self.create_subscription(Odometry, '/ground_truth', lambda m: setattr(self, 'gt', m), 10)
        self.create_subscription(String, '/explorer_state', lambda m: setattr(self, 'state', m.data), 10)
        self.done_pub = self.create_publisher(Bool, '/mission_done', 10)
        self.create_timer(0.1, self.step)

    def on_scan(self, k, m):
        valid = sorted(min(x, m.range_max) for x in m.ranges if not math.isnan(x) and x > 0)
        self.r[k] = valid[len(valid) // 2] if valid else m.range_max

    def label(self, xy, yaw, look=0.25):
        """前方 look 米内路口的类型，如 'R'、'L+S'、'L+R'、'DEAD'；否则 'PIPE'。"""
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        best = None
        for name, node in self.net['nodes'].items():
            d = node - xy
            ahead = float(d @ heading)
            side = abs(float(heading[0] * d[1] - heading[1] * d[0]))
            if -0.03 < ahead < look and side < 0.08 and (best is None or ahead < best[0]):
                best = (ahead, name)
        if best is None:
            return 'PIPE'
        node = self.net['nodes'][best[1]]
        exits = set()
        for other in self.adj[best[1]]:
            v = self.net['nodes'][other] - node
            rel = math.atan2(v[1], v[0]) - yaw
            rel = math.degrees(math.atan2(math.sin(rel), math.cos(rel)))
            if abs(rel) < 45:
                exits.add('S')
            elif 45 <= rel <= 135:
                exits.add('L')
            elif -135 <= rel <= -45:
                exits.add('R')
        if not exits:
            return 'DEAD'
        return 'PIPE' if exits == {'S'} else '+'.join(sorted(exits))

    def step(self):
        if self.finished or not (self.gt and self.imu and self.odom and len(self.r) == 3):
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        self.t0 = now if self.t0 is None else self.t0
        t = now - self.t0
        pos = self.gt.pose.pose.position
        xy = np.array([pos.x, pos.y])
        roll, pitch, _ = quat_rpy(self.imu.orientation)
        yaw = quat_rpy(self.gt.pose.pose.orientation)[2]
        tw = self.odom.twist.twist
        self.writer.writerow([round(t, 2), *(round(self.r[k], 4) for k in ('front', 'left', 'right')),
                              round(roll, 3), round(pitch, 3), round(yaw, 3), round(tw.linear.x, 3),
                              round(tw.angular.z, 3), round(pos.x, 3), round(pos.y, 3),
                              self.state, self.label(xy, yaw)])
        self.file.flush()
        for i, c in enumerate(self.checkpoints):
            if np.linalg.norm(c - xy) < 0.05:
                self.visited[i] = True
        cov = sum(self.visited) / len(self.visited)
        home = np.linalg.norm(xy - self.net['nodes'][self.net['start']]) < 0.2
        result = None
        if cov == 1.0 and home:
            result = 'success'
        elif abs(roll) > 1.2 or abs(pitch) > 1.2:
            result = 'flipped'
        elif t > self.timeout:
            result = 'timeout'
        if result:
            self.finished = True
            self.done_pub.publish(Bool(data=True))
            new = not os.path.exists(self.results)
            with open(self.results, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['trial', 'result', 'coverage', 'sim_time_s'])
                w.writerow([self.trial, result, round(cov, 3), round(t, 1)])
            self.get_logger().info(f'RESULT {result} coverage={cov:.0%} time={t:.1f}s')
            self.file.close()
            raise SystemExit


def main():
    rclpy.init()
    node = Monitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
