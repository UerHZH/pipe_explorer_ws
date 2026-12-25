"""相机云台基类：转到指定角度并拍一张稳定的图。时间一律按仿真时钟计。"""
import math
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, JointState
from std_msgs.msg import Float64

from .vision import make_panorama


class CameraRig(Node):
    def __init__(self, name):
        super().__init__(name)
        p = lambda n, v: self.declare_parameter(n, v).value
        self.n_images = p('n_images', 6)
        self.crop_bottom = p('crop_bottom', 0.25)
        self.highpass = p('highpass', 10.0)
        self.lowpass = p('lowpass', 3.0)
        self.img, self.pan = None, 0.0
        self.tilt, self.yaw = (0.0, 0.0), 0.0
        self.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data)
        self.pan_pub = self.create_publisher(Float64, '/cam_pan/cmd', 10)
        self.create_subscription(Image, '/camera/image_raw', self._on_img, 5)
        self.create_subscription(JointState, '/cam_pan/state', self._on_pan, 10)

    def _on_img(self, m):
        arr = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
        self.img = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, arr)

    def _on_imu(self, m):
        q = m.orientation
        self.tilt = (math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x ** 2 + q.y ** 2)),
                     math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x)))))
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

    def _on_pan(self, m):
        if m.position:
            self.pan = m.position[0]

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait(self, sec):
        end = self.now() + sec
        while self.now() < end and rclpy.ok():
            time.sleep(0.005)

    def capture(self, phi, settle=0.3, timeout=8.0):
        """云台转到 phi（弧度，相对车体），稳定后返回 (原始 RGB 图, 实际角度)。"""
        self.pan_pub.publish(Float64(data=float(phi)))
        t0 = self.now()
        while abs(self.pan - phi) > 0.01 and self.now() - t0 < timeout and rclpy.ok():
            time.sleep(0.005)
        t_ok = self.now() + settle
        self.wait(settle)
        # 渲染比仿真时钟慢时（尤其 rtf:=0 刚启动时），按实际时间等新画面；绝不使用旧画面
        wall = time.time()
        while self.img is None or self.img[0] < t_ok:
            if time.time() - wall > 90 or not rclpy.ok():
                raise RuntimeError('90 秒内没有收到新的相机画面，检查相机话题和渲染引擎')
            time.sleep(0.005)
        return self.img[1].copy(), self.pan

    def take_set(self):
        """云台每隔 2π/n 拍一张。返回 (原始图列表, 实际云台角列表, 各图的 (roll, pitch))。"""
        step = 2 * math.pi / self.n_images
        raws, angles, tilts = [], [], []
        for k in range(self.n_images):
            raw, ang = self.capture(k * step)
            raws.append(raw)
            angles.append(ang)
            tilts.append(self.tilt)
        return raws, angles, tilts

    def panorama(self, raws, angles, tilts):
        return make_panorama(raws, angles, tilts, highpass=self.highpass, lowpass=self.lowpass,
                             crop_bottom=self.crop_bottom)
