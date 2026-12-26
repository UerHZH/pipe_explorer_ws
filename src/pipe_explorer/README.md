# pipe_explorer

树状管网中的小型机器人自主探索仿真。支持 ROS 2 Humble + Gazebo Fortress 和 Jazzy + Harmonic。
思路参考 Nguyen et al., 2022 (Frontiers in Robotics and AI, doi:10.3389/frobt.2022.997415)。

## 安装与运行

先 `source /opt/ros/humble/setup.bash`（Jazzy 则换成 jazzy），让 $ROS_DISTRO 有值。

    sudo apt install ros-$ROS_DISTRO-ros-gz ros-$ROS_DISTRO-xacro ros-$ROS_DISTRO-robot-state-publisher ros-$ROS_DISTRO-teleop-twist-keyboard \
                     python3-numpy python3-scipy python3-skimage python3-pil python3-matplotlib
    mkdir -p ~/ws/src && cp -r pipe_explorer ~/ws/src/
    cd ~/ws && source /opt/ros/$ROS_DISTRO/setup.bash
    colcon build && source install/setup.bash
    ros2 launch pipe_explorer sim.launch.py                      # 多路口管网，带界面
    ros2 launch pipe_explorer sim.launch.py network:=tee headless:=true rtf:=0

遥控小车（不启动自主探索）:

    ros2 launch pipe_explorer sim.launch.py network:=tee explore:=false timeout:=3600
    ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.05 -p turn:=0.8

批量实验与画图（在 ~/ws 下）:

    bash src/pipe_explorer/scripts/run_trials.sh tee 20 0.15
    python3 src/pipe_explorer/scripts/plot_log.py logs/tee_d0.15/t1.csv

## launch 参数

network (straight / tee / network / 自定义 json 路径), diameter, speed, headless, explore,
range_noise, wheel_mu, pipe_mu, y_offset, yaw, timeout, rtf (0=不限速), log_dir, trial

## 实验 C：管道里的激光里程计退化

600 mm 直管、16 线 3D 雷达、匀速直行 5 m，离线比较 KISS-ICP、GenZ-ICP 和轮式里程计。

    pip install kiss-icp genz-icp          # Ubuntu 24.04 需在虚拟环境里装
    ros2 launch pipe_explorer lidar.launch.py scene:=smooth out:=data_l/smooth.npz headless:=true rtf:=0
    # scene: smooth / joints (每 1 m 一道 3x1 cm 凹槽) / bumps (稀疏小凸起) / rich (大而密的凸起)
    python3 src/pipe_explorer/scripts/eval_odometry.py data_l/*.npz

首次结果（体素 0.05 m，雷达噪声 1 cm，Humble + ogre 渲染，各录 1 次），5 m 行程的估计值:

| 场景 | KISS-ICP | GenZ-ICP |
|---|---|---|
| smooth | 0.00 m | 0.00 m |
| joints | 0.3 m | 0.8–1.5 m（两次评测不同） |
| bumps | 0.00 m | 0.00 m |
| rich | 0.23 m | 4.99 m |

- rich 场景里 GenZ-ICP 对体素敏感：0.03 / 0.05 / 0.1 m 时漂移 7% / 0.4% / 158%。
- 仿真里轮子几乎不打滑（轮式漂移约 1%），不代表实物。
- 16 线雷达在光滑壁面上的扫描线图案随车移动，ICP 容易对齐图案本身而估成“没动”（推测，未单独验证）。

## 常见问题

- 日志里出现 `Unable to create the rendering window`（虚拟机、无显卡或虚拟显示常见）：
  `export PIPE_RENDER_ENGINE=ogre` 后重新运行。
- Humble 上装的是 ros-humble-ros-gzharmonic 时：`export GZ_VERSION=harmonic`。
- 仿真异常退出后再次运行结果奇怪：检查残留进程 `pgrep -af "ign gazebo|gz sim"`。
- 无显示器的服务器上，Fortress 可能需要 `xvfb-run -a ros2 launch ...`。

## 项目 A：拓扑建图（参考 Li et al. 2023）

机器人在每个路口停车，转动相机拍 6 张图，拼成 360° 全景，和已知路口比较，建出拓扑图。

端到端建图（这组参数是实测过的）:

    cd ~/ws
    ros2 launch pipe_explorer sim.launch.py mapping:=true speed:=0.1 tof_rate:=8 \
        rtf:=0 timeout:=900 trial:=map1          # 加 headless:=true 不开界面

结果写在 logs/map1_map.json（看 map_correct、edges_missing、edges_wrong）
和 logs/map1_events.csv（每次路口事件的判断和得分）。

静态匹配实验（瞬移到各节点拍照，再离线分析）:

    ros2 launch pipe_explorer sim.launch.py experiment:=true headless:=true rtf:=0 phase:=perfect data_dir:=data
    ros2 launch pipe_explorer sim.launch.py experiment:=true headless:=true rtf:=0 phase:=noise data_dir:=data
    python3 src/pipe_explorer/scripts/analyze_sets.py data

等终端打印完所有 saved 后进程会自己退出。中断后重跑同一命令会跳过已采的数据。

建图相关参数: mapping, threshold (默认 0.23), active_vision (默认 false), av_gate, av_step,
highpass, lowpass, crop_bottom, cam_size, tof_rate, open_top (建图时保持 false)

已知限制:

- 停车位置偏 3 cm 左右就认不出已知路口（静态实验 0/28），会新建重复节点。
- 主动视觉能运行，但很耗时，效果还没评估，所以默认关闭。
- 阈值、滤波和停车距离是在 networks/network.json、150 mm 管径上调的，换管网要重新检查。

独立验证（networks/network_b.json，参数不变，Humble + ogre 渲染，各 1 次）:

- 居中静态匹配：24/24 认出已知节点，24/24 正确判新。
- 端到端建图（运行被单次时限截断，12 次事件）：11 次正确；1 次误匹配
  （死端 C 被认成拐角 A，得分 0.232，阈值 0.23），所以地图缺一个节点和一条边。

## 结构

| 文件 | 作用 |
|---|---|
| pipe_explorer/pipe_model.py | 管网 JSON 生成内壁网格和 world |
| urdf/robot.urdf.xacro | 四轮差速小车 + 3 个 ToF + IMU |
| pipe_explorer/explorer.py | 状态机：CRUISE / APPROACH / TURN，右手法则 |
| pipe_explorer/monitor.py | 用真值记录标签、覆盖率、成败 |
| pipe_explorer/camera_rig.py | 云台转动、拍照 |
| pipe_explorer/vision.py | 全景拼接和相似度计算 |
| pipe_explorer/topomap.py, mapper.py | 拓扑图和建图节点 |
| pipe_explorer/experiment.py | 静态采集实验 |

网络 JSON 用节点坐标和管段描述。当前只支持树状管网（无环）；右手法则在环路中会漏探。
管段建议不短于 0.5 m。

## 与原论文的差异

探索部分（Nguyen et al.）: 四轮代替轮腿；3 个状态代替 13 个；用 IMU 横滚角居中。
建图部分（Li et al.）: 柱面展开拼全景代替逐张匹配；用 IMU 校正倾斜；阈值 0.23 代替 0.36；
拍完不退回路口入口；拐角和死端也记为节点。
