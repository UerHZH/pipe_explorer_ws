# 下水管视觉定位（参考 Edwards et al. 2023, doi:10.3389/frobt.2023.1150508）

依赖: `sudo apt install python3-opencv python3-numpy`。视频和 CSV 不要提交到仓库。

    python3 prep.py Pipe1.avi Ground_truth_distances.csv Pipe1   # 读画面距离、展开管壁
    python3 gt.py Ground_truth_distances.csv                     # 匀速基线
    python3 ring.py Pipe1.avi --spacing 2.5 --csv Ground_truth_distances.csv --pipe Pipe1

## Pipe1 上目前的结论

- CSV 真值对应视频第 0–6289 帧，与画面叠加距离逐帧一致（平均差 0.0004 m）。
- 画面叠加距离就是答案，任何检测算法输入前必须遮掉（prep.overlay_mask）。
- 展开图估计接头间距约 2.5 m（该估计用了距离信息，只用于分析和标注）。
- `ring.py`（简单基线，不是论文方法）**目前不可用**：只用前 28 m 选参数时，
  后段平均误差约 7–14 m，而匀速基线全程约 2.7 m；对阈值也很敏感。
- 论文的接头检测流程已实现（`features.py` + `bok.py`），用固定环带当正样本时**没有复现成功**。
  参数只在前 28 m 上选：

| 特征 | 后段平均误差 | 检出接头数（应约 22） |
|---|---|---|
| SIFT | 61.9 m | 86 |
| SURF | 12.2 m | 29 |
| 匀速基线（全程） | 2.7 m | |

  环带正样本里大部分特征并不在接头线上，所以此前测得的低区分度（AUC 0.52–0.57）
  不能说明特征本身不行。下一步是用 `label_joints.py` 准确标出接头环再评测。
- 检查井分类器未实现：Pipe1 只有两个检查井，无法同时用于训练和测试。

运行论文流程（SURF + 手工标注）:

    bash build_surf.sh                                        # 只需一次，约 10-30 分钟
    python3 label_joints.py Pipe1.avi rings_pipe1.json        # 手工标注前 28 m 的接头环
    PYTHONPATH=$HOME/opencv_surf/build/lib/python3 python3 features.py Pipe1.avi s.npz 0 6290 --surf
    python3 bok.py s.npz --csv Ground_truth_distances.csv --rings rings_pipe1.json
