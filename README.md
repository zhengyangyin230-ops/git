
# 双目视觉点光源三维定位与重建项目

本项目基于 OpenCV 实现双目相机图像/视频的预处理、视差计算、点光源检测、三维位置估计和点云重建。项目主要面向低光照、类水下场景中的双目数据，通过相机标定参数对左右图像进行去畸变和极线校正，并结合 StereoSGBM、ORB 特征匹配和亮斑检测方法，估计点光源在相机坐标系下的三维位姿。

## 主要功能

- 双目图像左右视图拆分
- 双目图像去畸变与极线校正
- 低光照图像增强，包括白平衡、CLAHE 和 Gamma 校正
- 基于 StereoSGBM 的视差图生成
- 基于亮度和形状约束的点光源检测
- 点光源三维坐标、距离、方向、欧拉角和四元数估计
- 图像序列和双目视频逐帧处理
- 输出检测覆盖图、视差图、位姿 CSV、变换矩阵和点云数据
- 支持根据视差和亮度阈值过滤无效结果

## 项目结构

```text
version3/
├── preprocess.py           # 双目图像预处理：校正、增强、保存标定矩阵
├── stereo_pose.py          # 静态双目图像的视差计算与点光源位姿估计
├── stereo_video_pose.py    # 双目视频逐帧点光源位姿估计
├── reconstruct_3d.py       # 根据视差图重建彩色三维点云
├── split_new_images.py     # 将左右拼接图像拆分为 left/right
├── filter_results.py       # 根据视差和亮度阈值过滤结果
├── picture1/               # 双目图片数据及处理结果
└── vedio1/                 # 双目视频数据
```

## 环境依赖

```bash
pip install opencv-python numpy
```

## 使用流程

### 1. 拆分左右图像

如果原始图片是左右拼接格式，可以先拆分：

```bash
python split_new_images.py --input picture1/new
```

输出结果默认保存到：

```text
picture1/new/left
picture1/new/right
```

### 2. 图像预处理

对双目图像进行去畸变、极线校正和低光增强：

```bash
python preprocess.py --dataset picture1/1 --output picture1/1/preprocessed --overwrite
```

输出内容包括：

```text
preprocessed/
├── left/
├── right/
└── rectification_parameters.npz
```

### 3. 点光源位姿估计

```bash
python stereo_pose.py \
  --dataset picture1/1/preprocessed \
  --output picture1/1/results \
  --save-light-overlay
```

主要输出：

```text
results/
├── disparity/                    # 视差图
├── light_overlay_left/           # 左图点光源检测可视化
├── light_overlay_right/          # 右图点光源检测可视化
├── pointcloud/                   # ORB 匹配点三维坐标
├── poses/                        # 每帧 4x4 位姿变换矩阵
└── light_pose_estimates.csv      # 点光源位姿估计结果
```

### 4. 双目视频处理

```bash
python stereo_video_pose.py \
  --left-video vedio1/left/1-10.mp4 \
  --right-video vedio1/right/1-10.mp4 \
  --output vedio1/results_1_10 \
  --save-disparity \
  --save-overlay \
  --export-brightness
```

可选参数：

- `--frame-step`：每隔 N 帧处理一次
- `--start-frame`：指定起始帧
- `--max-frames`：限制处理帧数
- `--disable-enhancement`：关闭低光增强
- `--fill-misses`：检测失败时使用上一帧有效位姿补齐
- `--min-intensity`：按亮度阈值过滤帧
- `--min-mask-area`：按亮斑面积过滤帧
- `--estimate-frequency`：估计点光源闪烁频率

### 5. 三维点云重建

```bash
python reconstruct_3d.py \
  --dataset picture1/1/preprocessed \
  --output picture1/1/pointclouds
```

输出 `.ply` 格式点云文件，可使用 MeshLab、CloudCompare 等软件查看。

### 6. 结果过滤

```bash
python filter_results.py picture1/1/results
```

该脚本会根据视差和亮度阈值过滤无效帧，并同步删除对应的视差图和检测覆盖图。

## 输出字段说明

`light_pose_estimates.csv` 中主要字段包括：

- `pair_name`：图像对或视频帧名称
- `left_u`, `left_v`：左图点光源像素坐标
- `right_u`, `right_v`：右图点光源像素坐标
- `disparity_px`：视差值
- `x_m`, `y_m`, `z_m`：点光源三维坐标
- `distance_m`：点光源到相机的距离
- `dir_x`, `dir_y`, `dir_z`：方向向量
- `roll_deg`, `pitch_deg`, `yaw_deg`：欧拉角
- `qw`, `qx`, `qy`, `qz`：四元数

## 说明

项目中的相机内参、畸变参数、旋转矩阵和平移向量目前写在 `preprocess.py` 中，适用于当前数据采集设备。如果更换双目相机或采集环境，需要重新标定并更新对应参数。通常用MATLAB标定，b站有教程
```

这是我大二跟着老师做的一个小项目，没出成果，误差3%左右，如果有人用这段代码实验了，希望告诉我一下结果如何，我想知道是我们的代码问题还是相机或者拍摄环境的问题。全程用codex编程（2025年9月的codex）
不知道现在再用codex编一次效果怎么样
