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
- 论文方法（特征词袋 + 圆拟合接头检测、检查井纠偏）尚未实现。
