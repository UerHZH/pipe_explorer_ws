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
- 论文的接头检测流程已实现（`features.py` + `bok.py`），**在 Pipe1 上没有复现成功**。
  参数只在前 28 m 上选：

| 特征与标注 | 后段平均误差 | 检出接头（应约 22） |
|---|---|---|
| SIFT，固定环带 | 61.9 m | 86 |
| SURF，固定环带 | 12.2 m | 29 |
| SURF，手工标注 `rings_pipe1.json` | 6.9 m | 18 |
| SURF，手工标注，修正特征掩码圆心 | 19.2 m | 31 |
| 匀速基线（全程） | 2.7 m | |

  手工标注后，SURF 区分接头线与管壁的 AUC 约 0.7（固定环带时约 0.52，两者算法不同）。
  接头线上的特征只占约 10%，筛出的点多数仍是管壁，均值拟合圆很不稳定，
  参数稍有变化结果就大幅波动。后段数据已经看过多次，继续调参不能再算独立测试。
  Pipe2、Pipe3 尚未使用，可作为新的测试数据。
- 改用小型卷积网络检测接头（`cnn.py`，本仓库的改进，不是论文方法）：
  留出的接头上定位接头环接近全对（中位误差约 4 px），但**计数结果随训练随机种子波动很大**：
  4 个种子的后段平均误差为 2.80、8.62、3.32、9.61 m（参数只在前 28 m 上选）。
  仓库里的 `joint_cnn.pt` 是种子 0（最好的一个），不能代表稳定水平。计数环节需要改进，
  Pipe2 尚未使用，留作独立测试。
- **Pipe2 独立测试（模型和计数参数在运行前冻结，只来自 Pipe1 前 28 m）：失败。**
  集成模型检出 22 个，12 个接头命中 7 个，误检 15 个，平均定位误差 19.4 m
  （单个种子 17–73 m；匀速基线 0.65 m；估计值恒为 0 是 16.6 m）。
  Pipe2 是光滑橙色管壁、接头为细亮线，Pipe1 是深色线，单一管道的训练样本没有推广能力。
  接头位置（人工从展开图读出，仅评测用）间距约 3.07 m；即使 12 个全对，阶梯式估计的误差也有约 1.7 m。

      python3 cnn.py frozen Pipe2.avi --centre auto --csv Ground_truth_distances.csv --pipe Pipe2
- 检查井分类器未实现：Pipe1 只有两个检查井，无法同时用于训练和测试。

运行论文流程（SURF + 手工标注）:

    bash build_surf.sh                                        # 只需一次，约 10-30 分钟
    python3 label_joints.py Pipe1.avi rings_pipe1.json        # 仓库里已有标注，可跳过
    PYTHONPATH=$HOME/opencv_surf/build/lib/python3 python3 features.py Pipe1.avi s.npz 0 6290 --surf
    python3 bok.py s.npz --csv Ground_truth_distances.csv --rings rings_pipe1.json

运行卷积网络版本:

    python3 -m venv --system-site-packages ~/venv_pipe && source ~/venv_pipe/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python3 cnn.py train Pipe1.avi rings_pipe1.json
    python3 cnn.py eval Pipe1.avi --csv Ground_truth_distances.csv
