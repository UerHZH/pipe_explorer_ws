#!/usr/bin/env bash
# 编译带 SURF（nonfree）的 OpenCV，单独装在 ~/opencv_surf，不影响系统和 ROS 的 OpenCV。
# 用法: bash build_surf.sh      之后只在需要 SURF 的命令前加 PYTHONPATH（不要写进 ~/.bashrc）。
set -e
VER=4.10.0
ROOT=$HOME/opencv_surf
sudo apt install -y git cmake g++ make python3-dev python3-numpy pkg-config \
  libavcodec-dev libavformat-dev libswscale-dev
mkdir -p "$ROOT" && cd "$ROOT"
[ -d opencv ] || git clone --depth 1 --branch $VER https://github.com/opencv/opencv.git
[ -d opencv_contrib ] || git clone --depth 1 --branch $VER https://github.com/opencv/opencv_contrib.git
cmake -S opencv -B build -DCMAKE_BUILD_TYPE=Release -DOPENCV_ENABLE_NONFREE=ON \
  -DOPENCV_EXTRA_MODULES_PATH="$ROOT/opencv_contrib/modules" \
  -DBUILD_LIST=core,imgproc,imgcodecs,videoio,features2d,flann,calib3d,xfeatures2d,python3 \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DWITH_CUDA=OFF -DWITH_GTK=OFF \
  -DPYTHON3_EXECUTABLE=/usr/bin/python3
cmake --build build -j"$(nproc)"
PYTHONPATH="$ROOT/build/lib/python3" /usr/bin/python3 -c "import cv2; cv2.xfeatures2d.SURF_create(); print('SURF OK', cv2.__version__)"
echo "用法: PYTHONPATH=$ROOT/build/lib/python3 python3 features.py Pipe1.avi s.npz 0 6290 --surf"
