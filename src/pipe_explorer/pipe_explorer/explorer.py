"""基于 3 个 ToF + IMU + 里程计的状态机：右手法则遍历树状管网。

状态: CRUISE 直行居中 -> APPROACH 发现侧向开口，走到路口中心 -> TURN 原地转向
控制器只用机载传感器，不读真值。
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data as QOS
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, String


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, limit):
    return max(-limit, min(limit, v))


class Explorer(Node):
    def __init__(self):
        super().__init__('explorer')
        p = lambda n, v: self.declare_parameter(n, v).value
        R = p('diameter', 0.15) / 2
        self.v = p('speed', 0.05)
        self.k_center = p('k_center', 4.0)
        ratio = p('open_ratio', 1.45)
        self.confirm = p('confirm', 3)
        self.k_roll = p('k_roll', 1.5)
        self.survey_on = p('survey', False)
        self.pending, self.started = None, False
        mount_x, mount_z, angle = 0.043, 0.027 + 0.018 + 0.008, math.pi / 6
        self.r1 = math.sqrt(R ** 2 - (R - mount_z) ** 2)     # 传感器高度处的管道半宽
        self.open_thr = ratio * self.r1 / math.sin(angle)    # 侧向读数超过它 = 有开口
        self.wall_at_center = self.r1 - mount_x              # 车在路口中心时的前向读数
        # 第一次看到开口后还要走多远才到路口中心；后一项是仿真里实测的修正量
        self.advance = mount_x + self.r1 / math.tan(angle) + self.r1 + p('advance_offset', 0.44 * R)
        self.dead_end = 0.04

        self.r = {}
        self.yaw, self.roll, self.pitch = None, 0.0, 0.0
        self.s = 0.0
        self.last_xy = None
        self.state, self.done = 'CRUISE', False
        self.heading = None
        self.reset_openings(0.05)

        for k in ('front', 'left', 'right'):
            self.create_subscription(LaserScan, f'/tof/{k}', lambda m, k=k: self.on_scan(k, m), QOS)
        self.create_subscription(Imu, '/imu', self.on_imu, QOS)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Bool, '/mission_done', lambda m: setattr(self, 'done', m.data), 10)
        self.create_subscription(Bool, '/survey_done', self.on_survey_done, 10)
        self.survey_pub = self.create_publisher(String, '/survey_request', 10)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/explorer_state', 10)
        self.create_timer(0.05, self.step)

    def on_scan(self, k, m):
        valid = sorted(min(x, m.range_max) for x in m.ranges if not math.isnan(x) and x > 0)
        self.r[k] = valid[len(valid) // 2] if valid else m.range_max

    def on_imu(self, m):
        q = m.orientation
        self.roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x ** 2 + q.y ** 2))
        self.pitch = math.asin(clamp(2 * (q.w * q.y - q.z * q.x), 1.0))
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

    def on_odom(self, m):
        xy = (m.pose.pose.position.x, m.pose.pose.position.y)
        if self.last_xy:
            self.s += math.dist(xy, self.last_xy)
        self.last_xy = xy

    def on_survey_done(self, m):
        if self.state == 'SURVEY' and self.pending:
            action, self.pending = self.pending, None
            self.state = 'CRUISE'
            action()

    def survey(self, kind, then):
        """停车并请求建图节点拍照；拍完后再执行 then（转向/直行/掉头）。"""
        if not self.survey_on:
            then()
            return
        self.state, self.pending = 'SURVEY', then
        self.pub.publish(Twist())
        self.survey_pub.publish(String(data=kind))

    def reset_openings(self, blind):
        self.hits = {'left': 0, 'right': 0}
        self.seen = {'left': False, 'right': False}
        self.first_s = None
        self.blind_until = self.s + blind

    def start_turn(self, delta, why):
        self.get_logger().info(f'{why}: 转 {math.degrees(delta):.0f} 度')
        self.heading = wrap(self.heading + delta)
        self.state = 'TURN'

    def pass_straight(self):
        self.get_logger().info('仅左支管: 直行通过')
        self.state = 'CRUISE'
        self.reset_openings(self.r1 + 0.06)

    def detect(self):
        tilted = (abs(self.pitch) > 0.2 or abs(self.roll) > 0.15
                  or abs(wrap(self.heading - self.yaw)) > 0.15)
        if self.s < self.blind_until or tilted:
            self.hits = {'left': 0, 'right': 0}     # 车身倾斜或没摆正时读数不可信
            return
        for side in ('left', 'right'):
            self.hits[side] = self.hits[side] + 1 if self.r[side] > self.open_thr else 0
            if self.hits[side] >= self.confirm and not self.seen[side]:
                self.seen[side] = True
                if self.first_s is None:
                    self.first_s = self.s - self.v * 0.05 * (self.confirm - 1)
                    self.state = 'APPROACH'

    def step(self):
        if self.yaw is None or len(self.r) < 3:
            return
        if self.heading is None:
            self.heading = self.yaw
        if self.state == 'SURVEY':      # 建图节点可能在发 cmd_vel，这里不要覆盖
            return
        if self.survey_on and not self.started:
            self.started = True
            self.survey('START', lambda: None)
            return
        cmd = Twist()
        err = wrap(self.heading - self.yaw)
        front, left, right = self.r['front'], self.r['left'], self.r['right']

        if self.done:
            pass
        elif self.state == 'TURN':
            if abs(err) < 0.04:
                self.state = 'CRUISE'
                self.reset_openings(0.05)
            else:
                cmd.angular.z = math.copysign(min(1.2, max(0.4, 2.5 * abs(err))), err)
        else:
            self.detect()
            cmd.linear.x = self.v
            # 圆管里横滚角直接反映横向偏移：右壁偏高 (roll<0) 就向左修正
            steer = 2.0 * err - self.k_roll * self.roll
            if left < self.open_thr and right < self.open_thr:
                steer += self.k_center * (left - right)
            cmd.angular.z = clamp(steer, 0.8)

            if self.state == 'APPROACH':
                wall_ahead = front < 0.2
                travelled = self.s - self.first_s
                # 前方有墙时以前向读数为准，里程计兜底，避免顶墙爬升
                arrived = (front <= self.wall_at_center + 0.003 or travelled >= self.advance + 0.02
                           if wall_ahead else travelled >= self.advance)
                if arrived:
                    if self.seen['right']:          # 右手法则：右 > 直 > 左
                        self.survey('JUNCTION', lambda: self.start_turn(-math.pi / 2, '右侧开口'))
                    elif not wall_ahead:
                        self.survey('JUNCTION', self.pass_straight)
                    else:
                        self.survey('CORNER', lambda: self.start_turn(math.pi / 2, '仅左侧开口'))
            elif front < self.dead_end and abs(self.pitch) < 0.2:
                self.survey('DEADEND', lambda: self.start_turn(math.pi, '死端'))
            if self.state in ('TURN', 'SURVEY'):
                cmd = Twist()

        self.pub.publish(cmd)
        self.state_pub.publish(String(data=self.state))


def main():
    rclpy.init()
    try:
        rclpy.spin(Explorer())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
