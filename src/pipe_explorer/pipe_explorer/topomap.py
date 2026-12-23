"""拓扑地图：路口数据库 + 无向图。不依赖 ROS。"""
from .vision import set_similarity


class TopoMap:
    def __init__(self, threshold):
        self.threshold = threshold
        self.db = []          # db[i] = 节点 i 的全景图
        self.edges = {}       # frozenset({i, j}) -> 标签（按首次经过的顺序编号）
        self.last = None

    def best_match(self, pano):
        """与数据库中每个路口比较，返回得分最高的结果；库为空返回 None。"""
        best = None
        for j, ref in enumerate(self.db):
            r = set_similarity(pano, ref)
            if best is None or r['score'] > best['score']:
                best = dict(r, node=j)
        return best

    def add_node(self, pano):
        self.db.append(pano)
        return len(self.db) - 1

    def visit(self, node):
        """机器人到达 node：与上一个节点之间补边（如果还没有）。"""
        if self.last is not None and self.last != node:
            key = frozenset((self.last, node))
            if key not in self.edges:
                self.edges[key] = len(self.edges) + 1
        self.last = node

    def graph(self):
        return {'nodes': list(range(len(self.db))),
                'edges': [[*sorted(k), v] for k, v in self.edges.items()]}
