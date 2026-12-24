#!/usr/bin/env bash
# 批量无界面实验。用法（先 source install/setup.bash）:
#   bash src/pipe_explorer/scripts/run_trials.sh tee 20 0.15
NET=${1:-tee}; N=${2:-10}; DIAM=${3:-0.15}; OUT=$PWD/logs/${NET}_d${DIAM}
mkdir -p "$OUT"
rand() { awk -v s="$1" -v lo="$2" -v hi="$3" 'BEGIN{srand(s); rand(); printf "%.4f", lo+rand()*(hi-lo)}'; }
for i in $(seq 1 "$N"); do
  export GZ_PARTITION=trial_$$_$i IGN_PARTITION=trial_$$_$i
  setsid ros2 launch pipe_explorer sim.launch.py headless:=true network:="$NET" \
    diameter:="$DIAM" rtf:=0 timeout:=400 log_dir:="$OUT" trial:="t$i" \
    y_offset:=$(rand $((i*7)) -0.01 0.01) yaw:=$(rand $((i*13)) -0.1 0.1) \
    range_noise:=$(rand $((i*17)) 0.001 0.008) wheel_mu:=$(rand $((i*23)) 0.6 1.2) \
    > "$OUT/t$i.log" 2>&1 < /dev/null &
  P=$!
  # 等到本次结果写出，或仿真异常退出
  while kill -0 $P 2>/dev/null && ! grep -q "^t$i," "$OUT/results.csv" 2>/dev/null; do sleep 2; done
  sleep 1
  kill -INT -- -$P 2>/dev/null; sleep 3; kill -9 -- -$P 2>/dev/null
  pkill -9 -f "([g]z sim|[i]gn gazebo).*pipe_world"   # 防止残留的 Gazebo 进程污染下一次实验
  grep "^t$i," "$OUT/results.csv" || echo "t$i 异常退出，见 $OUT/t$i.log"
done
awk -F, 'NR>1{n++; if($2=="success")s++} END{if(n) printf "成功率 %d/%d\n", s, n}' "$OUT/results.csv"
