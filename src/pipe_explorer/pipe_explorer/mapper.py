"""路口拓扑建图节点：在路口转相机拍一圈 -> NCC 匹配 -> 已知/新路口 -> 更新拓扑图。

流程（对应 Li et al. 2023）:
  1. 探索器到达路口中心后发 /survey_request，并停车。
  2. 本节点拍 6 张图，与数据库中每个路口比较。
  3. 相似度 >= 阈值 → 已知路口；否则（可选）主动视觉：按估计的相对角度对齐云台，
     再前/后/左/右各微调 2 cm 重拍，取最好的；仍低于阈值才建新节点。
真值 (/ground_truth) 只用于评测，不参与决策。
"""
import csv
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String

from .camera_rig import CameraRig
from .pipe_model import load_network
from .topomap import TopoMap
from .vision import angle_diff, set_similarity


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


class Mapper(CameraRig):
    def __init__(self):
        super().__init__('mapper')
        p = lambda n, v: self.declare_parameter(n, v).value
        self.thr = p('threshold', 0.23)
        self.av_gate = p('av_gate', 0.12)
        self.use_av = p('active_vision', True)
        self.av_step = p('av_step', 0.02)
        self.trial = p('trial', 'run')
        self.out = p('log_dir', 'logs')
        self.net = load_network(p('network', ''))
        os.makedirs(self.out, exist_ok=True)
        self.map = TopoMap(self.thr)
        self.node_gt = {}            # 地图节点 -> 真值节点名（评测用）
        self.node_heading = {}       # 地图节点 -> 建立时的真值朝向（评测用）
        self.events = []
        self.odom_xy, self.gt = (0.0, 0.0), None
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(Odometry, '/ground_truth', lambda m: setattr(self, 'gt', m), 10)
        self.create_subscription(String, '/survey_request', self._on_request, 10)
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.done = self.create_publisher(Bool, '/survey_done', 10)
        self.busy = False

    # ---------- 传感器 ----------
    def _on_odom(self, m):
        self.odom_xy = (m.pose.pose.position.x, m.pose.pose.position.y)

    def _on_request(self, m):
        if not self.busy:
            self.busy = True
            threading.Thread(target=self.survey, args=(m.data,), daemon=True).start()

    # ---------- 底盘小动作（只用于主动视觉） ----------
    def turn_to(self, target, tol=0.03, timeout=15.0):
        t0 = self.now()
        while self.now() - t0 < timeout:
            err = angle_diff(target, self.yaw)
            if abs(err) < tol:
                break
            w = Twist()
            w.angular.z = math.copysign(min(1.0, max(0.35, 2.0 * abs(err))), err)
            self.cmd.publish(w)
            time.sleep(0.02)
        self.cmd.publish(Twist())
        self.wait(0.3)

    def drive(self, dist, speed=0.04, timeout=15.0):
        x0, t0 = self.odom_xy, self.now()
        while math.dist(self.odom_xy, x0) < abs(dist) and self.now() - t0 < timeout:
            w = Twist()
            w.linear.x = math.copysign(speed, dist)
            self.cmd.publish(w)
            time.sleep(0.02)
        self.cmd.publish(Twist())
        self.wait(0.3)

    def move_body(self, fwd, left):
        """相对当前位姿在车体系下平移 (fwd, left) 米。"""
        yaw0 = self.yaw
        if abs(left) > 1e-6:
            self.turn_to(yaw0 + math.copysign(math.pi / 2, left))
            self.drive(abs(left))
            self.turn_to(yaw0)
        if abs(fwd) > 1e-6:
            self.drive(fwd)

    # ---------- 核心流程 ----------
    def survey(self, kind):
        try:
            self._survey(kind)
        except Exception as e:  # 出错也要放行探索器，否则卡死
            self.get_logger().error(f'survey 失败: {e!r}')
        finally:
            self.done.publish(Bool(data=True))
            self.busy = False

    def _survey(self, kind):
        t_start = time.time()
        pano = self.panorama(*self.take_set())
        best = self.map.best_match(pano)
        av_used, first_score = False, best['score'] if best else None
        if best and self.use_av and self.av_gate <= best['score'] < self.thr:
            av_used = True
            best = self.active_vision(best)
        if best and best['score'] >= self.thr:
            node, decision = best['node'], 'known'
        else:
            node, decision = self.map.add_node(pano), 'new'
        self.map.visit(node)
        self.record(kind, node, decision, best, first_score, av_used, time.time() - t_start)

    def active_vision(self, best):
        """候选得分不够高时，前/后/左/右各挪 av_step 米重拍，取与候选节点最像的一次。"""
        ref = self.map.db[best['node']]
        self.get_logger().info(f'主动视觉: 候选节点 {best["node"]} 初始得分 {best["score"]:.2f}')
        for fwd, left in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            fwd, left = fwd * self.av_step, left * self.av_step
            self.move_body(fwd, left)
            r = set_similarity(self.panorama(*self.take_set()), ref)
            self.move_body(-fwd, -left)
            self.get_logger().info(f'  位移 ({fwd:+.2f},{left:+.2f}) 得分 {r["score"]:.2f}')
            if r['score'] > best['score']:
                best = dict(r, node=best['node'])
            if best['score'] >= self.thr:
                break
        return best

    # ---------- 评测记录（用真值，不参与决策） ----------
    def gt_node(self):
        if self.gt is None:
            return None, None
        pos = self.gt.pose.pose.position
        name, d = min(((k, math.dist((pos.x, pos.y), v)) for k, v in self.net['nodes'].items()),
                      key=lambda x: x[1])
        return (name if d < 0.2 else None), yaw_of(self.gt.pose.pose.orientation)

    def record(self, kind, node, decision, best, first_score, av_used, wall):
        gt_name, gt_yaw = self.gt_node()
        rel_gt = rel_err = None
        if decision == 'new':
            self.node_gt[node], self.node_heading[node] = gt_name, gt_yaw
        elif gt_yaw is not None and node in self.node_heading:
            rel_gt = angle_diff(gt_yaw, self.node_heading[node])
            rel_err = abs(angle_diff(best['rel_angle'], rel_gt))
        if decision == 'known':
            ok = self.node_gt.get(node) == gt_name
        else:   # 新建节点正确 = 此前地图里没有该真值位置
            ok = list(self.node_gt.values()).count(gt_name) == 1
        self.events.append({
            'idx': len(self.events), 'kind': kind, 't': round(self.now(), 1), 'gt_node': gt_name,
            'decision': decision, 'map_node': node, 'correct': ok,
            'first_score': None if first_score is None else round(first_score, 3),
            'score': None if best is None else round(best['score'], 3),
            'active_vision': av_used, 'rel_est_deg': None if best is None else round(math.degrees(best['rel_angle']), 1),
            'rel_gt_deg': None if rel_gt is None else round(math.degrees(rel_gt), 1),
            'rot_err_deg': None if rel_err is None else round(math.degrees(rel_err), 1),
            'wall_s': round(wall, 1)})
        self.get_logger().info(f'路口事件 {self.events[-1]}')
        self.save()

    def save(self):
        with open(os.path.join(self.out, f'{self.trial}_events.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(self.events[0]))
            w.writeheader()
            w.writerows(self.events)
        true_edges = {frozenset(e) for e in self.net['pipes']}
        mapped = {frozenset((self.node_gt.get(a), self.node_gt.get(b)))
                  for a, b, _ in self.map.graph()['edges']}
        # 只比较“已探索到的真值节点”之间的边
        # 以真值记录的“实际到过哪些节点”为准；只看地图自己记的节点会漏掉被误匹配吞掉的节点
        seen = {e['gt_node'] for e in self.events} - {None}
        expect = {e for e in true_edges if e <= seen}
        # 把途经的 2 度节点（拐角）也当节点，所以真值边直接比较即可
        summary = {'trial': self.trial, 'map_nodes': len(self.map.db), 'gt_nodes_visited': len(seen),
                   'graph': self.map.graph(), 'node_to_gt': self.node_gt,
                   'events_correct': sum(1 for e in self.events if e['correct']),
                   'events_total': len(self.events),
                   'edges_missing': [sorted(x) for x in expect - mapped],
                   'edges_wrong': [sorted(x) for x in mapped - true_edges],
                   'map_correct': all(e['correct'] for e in self.events)
                   and len(self.map.db) == len(seen) and mapped == expect
                   and len(set(self.node_gt.values())) == len(self.node_gt)}
        with open(os.path.join(self.out, f'{self.trial}_map.json'), 'w') as f:
            json.dump(summary, f, indent=1, default=str)


def main():
    rclpy.init()
    node = Mapper()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
