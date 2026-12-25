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
- 论文的接头检测流程已实现（`features.py` + `bok.py`，SURF 换成 SIFT），**在 Pipe1 上没有复现成功**：

| 项目 | 结果 |
|---|---|
| 关键点距离区分“接头环带/普通管壁”的 AUC | 约 0.56（0.5 为随机） |
| 按前 28 m 选参数后的测试段平均误差 | 61.9 m（检出 86 个接头，应约 22 个） |
| 540 组参数中测试段最好的一组（看着答案挑的） | 3.43 m |
| 匀速基线（全程） | 2.69 m |

  可能原因（未逐一验证）：SIFT 代替 SURF；训练标注只是固定环带，不是逐张勾出的接头；
  参数搜索范围与论文不同。这个结果不说明论文方法本身无效。
- 检查井分类器未实现：Pipe1 只有两个检查井，无法同时用于训练和测试。

运行论文流程:

    python3 features.py Pipe1.avi f.npz 0 6290      # 约 10 分钟
    python3 bok.py f.npz --csv Ground_truth_distances.csv
