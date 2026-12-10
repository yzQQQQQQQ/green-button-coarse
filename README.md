# 绿色按钮右臂粗定位（接触点后退 10 cm）

从 Orin 的 `~/new_robot_wall75` 备份于 2026-12-10。对应“具身比赛”中已由操作者反馈粗定位准确的版本；不含正在开发的腕部精定位。

## 目标定义

`initial_pose.py` 中 `STANDOFF = 0.100` m，`OFFSET_FRAME = base_link_-X`。
目标 TCP 坐标为 `按钮中心坐标 - [0.100, 0, 0]`，坐标系为 `base_link`。
这是沿机身坐标系 −X 后退 100 mm，不是沿相机视线或按钮表面法向后退。
到位后停止，不包含接触、按压或腕部微调。

## 运行环境与部署

- Ubuntu / ROS 2 Humble、MoveIt 2、厂家 `em_robot_moveit2` 工作空间及真实 CAN 硬件插件。
- Python 依赖：NumPy、SciPy、OpenCV、PyYAML，以及 ROS 消息、服务和 rclpy。
- 当前设备使用 ROS_DOMAIN_ID=41；路径和 CycloneDDS 配置见 `robot_env.bash`。
- 头部 RGB-D、升降/云台状态、机械臂状态及 MoveIt 服务必须已正常运行。
- 相机外参读取 `~/make/src/config/vision_extrinsics.yaml` 及其 `solution` 指向的标定文件。标定、厂家模型与驱动均是外部依赖，不随源码仓库发布；更换设备必须重新核对。
- 本目录不是完整厂家系统备份，不会自动安装或启动厂家驱动。

在 Orin 的本目录编译碰撞检查程序：

```bash
source ./robot_env.bash
cmake -S scene_checker_src -B build/scene_checker
cmake --build build/scene_checker -j2
cp build/scene_checker/coarse_scene_checker ./coarse_scene_checker
```

## 使用

先仅预览（像素坐标应按当前画面调整，326/349 是该次现场目标）：

```bash
bash ./run_right.sh --button-uv 326 349
```

确认现场、轨迹预览与控制器状态后，显式执行并在提示处输入 MOVE：

```bash
bash ./run_right.sh --button-uv 326 349 --execute
```

原版本保留 `--auto-start` 参数，可跳过交互提示；备份时没有调用任何执行命令。
`--check-dispatch` 验证至下发前的检查；`--resume RUN_ID` 复用本机已有轨迹并重新检查。
运行结果与 `route.jpg` 保存在 `runs/`，不纳入 Git。

## 文件

- `run_right.py` / `.sh`：采集、目标选择、轨迹预览、检查与执行入口。
- `button_head_observation.py`、`coarse_button_check.py`：绿色按钮与 RGB-D 多帧观测。
- `wall_plan.py`、`wall_live_path.py`、`wall_scene.py`：规划、现场轨迹检查与单墙场景。
- `wall_execute.py`、`right_joint_feedback.py`：真实控制器核验、轨迹下发、反馈与停止检查。
- `head_mount_fk.py`、`lift_model.py`：头部与升降几何；`initial_pose.py` 定义 100 mm 偏移。
- `scene_checker_src/`：MoveIt 碰撞检查器 C++ 源码与 CMake 配置。
- `SOURCE_SHA256.json`：从设备备份的脚本摘要，便于核对原版。

场景代码采用 x=0.750 m 的单墙模型，并非任意环境的完整避障系统。仓库上传只做源码备份与静态检查，未重新执行实机运动验收。
