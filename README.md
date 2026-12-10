# 绿色按钮右臂粗定位（接触点后退 10 cm）

此仓库包含 Orin 上的右臂绿钮粗定位代码。2026-12-11 更新为保持当前夹爪朝向的版本。

## 目标定义

`initial_pose.py` 中 `STANDOFF = 0.100` m，`OFFSET_FRAME = base_link_-X`。
目标 TCP 坐标为 `按钮中心坐标 - [0.100, 0, 0]`，坐标系为 `base_link`。
停距沿 `base_link` 的 X 轴计算。原停点没有可行解时，保持 X 向停距，在 Y/Z 平面按 2 mm 步长搜索，半径上限为 20 mm。
规划使用实时关节反馈和正运动学获得 `right_tcp` 相对 `body_link` 的完整朝向。路径采样和执行前复查都要求朝向偏差的保守上界不超过 1°。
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

先用头部相机识别绿钮并只做规划预检：

```bash
bash ./run_right.sh --check-dispatch
```

画面里有多个绿色目标时，可以加 `--button-uv U V` 选定当前画面中的绿钮。`bash ./plan_green.sh` 也可单独生成只规划报告。

确认现场、轨迹预览与控制器状态后，显式执行并在提示处输入 MOVE：

```bash
bash ./run_right.sh --button-uv 326 349 --execute
```

原版本保留 `--auto-start` 参数，可跳过交互提示；备份时没有调用任何执行命令。
`--check-dispatch` 只验证至下发前的检查。`--resume RUN_ID` 可复用本机使用当前朝向模式生成的轨迹，并重新检查。
运行结果与 `route.jpg` 保存在 `runs/`，不纳入 Git。

## 文件

- `run_right.py` / `.sh`：采集、目标选择、轨迹预览、检查与执行入口。
- `button_head_observation.py`、`coarse_button_check.py`：绿色按钮与 RGB-D 多帧观测。
- `wall_plan.py`、`wall_live_path.py`、`wall_scene.py`：规划、现场轨迹检查与单墙场景。
- `wall_execute.py`、`right_joint_feedback.py`：真实控制器核验、轨迹下发、反馈与停止检查。
- `head_mount_fk.py`、`lift_model.py`：头部与升降几何；`initial_pose.py` 定义 100 mm 偏移。
- `scene_checker_src/`：MoveIt 碰撞检查器 C++ 源码与 CMake 配置。
- `SOURCE_SHA256.json`：绿钮粗定位脚本的 SHA-256 摘要，按仓库的 LF 换行计算。

场景代码采用 x=0.750 m 的单墙模型。当前版本已使用真机关节反馈和虚拟目标验证规划及碰撞检查。现场缺少有效绿钮观测，实时绿钮的规划结果仍待验证。

## B1、B2、E1 粗定位

`locate_b1_b2_e1.py` 按 **B1 → B2 → E1** 输出。识别部分沿用 `nine-control-recognition` 的 `c6faeeb` 版本和随附 YOLO 权重。其他控件的检测框可以作为编号的布局线索。每个目标至少需要三帧且过半数观测通过，三维中心和表面法向还需跨帧一致。任一目标未通过时，报告保留该目标的拒绝原因和其他目标的结果，程序返回非零退出码。

在 ROS 2 Humble 的 Orin 上加载现有环境，确保同一 Python 解释器能导入 `ultralytics`、`cv_bridge`、`numpy`、`cv2` 和 `scipy`。实时定位使用头部相机的对齐 RGB-D、相机内外参、升降和云台反馈。

```bash
source ./robot_env.bash
/usr/bin/python3 locate_b1_b2_e1.py
```

输出保存在 `runs/three_controls_*/result.json`。`point_m` 是 `base_link` 下的三维中心，`preapproach_m` 是沿该坐标系 −X 后退 0.100 m 的 TCP 目标。每帧的标注图保存在同一目录。

加 `--plan` 可在 MoveIt 和碰撞检查器已就绪时，按同一顺序计算三条独立的规划预览。每条都以本次采集时的机械臂状态为起点，报告中的轨迹用于预览。此入口只受理定位和规划预览参数。

```bash
/usr/bin/python3 locate_b1_b2_e1.py --plan
```

离线回放可用 `--snapshot 帧1.npz 帧2.npz 帧3.npz`，提供至少三次独立采集。每个文件内需有 `rgb`（BGR8）、`depth`（已配准的 uint16 毫米深度）、`k`、`d` 和 `T`（采集时的光学坐标系到 `base_link` 变换），与原程序的 `measurement.npz` 格式一致。当前几何验证使用历史 RGB 图和合成对齐深度，三控件实机深度及规划仍待现场复验。
