# Module II v8 运行核心

来自独立工作区 arena5_module2_online_ws 的 2026-12-14 冻结候选。原候选清单 SHA-256 为 `48c362727b93fc91f03f0d41140fcab9d89a088800f8a28225294dd295aaf44e`。本目录携带 v8 推理链、权重、可移植 CPU 内核、可选 AVX-512 内核和 ROS 2 节点。运行无需访问原工作区或训练数据。

## 运行边界

- v8 从 Helios 5515 的 3D 点云获取行人位置，使用 100 ms 点云拼接、运动补偿、地图过滤、重连和概率传播。模式顺序为 Pass、Surprised、Curious、Scared、Threatening。保留 v4、v5 和长时融合等运行时依赖。v8 使用冻结的动作条件 SDE 和独立的分层经验半径。
- 专用进程通过 `run.sh` 选择本目录下的同名 Python 包。不要在共享终端全局导出这些路径。平台原有的 `arena_human_model`、默认启动及控制保持原样。工具默认把编译结果放到平台根目录的 `.cache/module2_v8/lib`，可用 `ARENA_V8_DATA` 指定独立绝对目录。移植仅在 `io.py` 调整本地库根目录，估计和评分算法不变。
- 需要已有点云、地图坐标系里程计及匹配的静态地图。本次不迁移 Isaac 传感器生成端、训练器或仿真场景。平台默认场景不会因此创建 Helios 点云。传感器配置见 [helios32.yaml](config/sensors/helios32.yaml)，默认安装高度 0.3485 m。
- 输出可供人群场、走廊人数和总体风险负担研究。进入、阻塞复核只增加告警，不能据此放行。空状态返回 `unavailable`。原版在 R6 两个评价区域对 99 个和 27 个有效动作对都弃判。未集成离线 G10、G11 修正或主动塑形控制。

## 构建与检查

从平台根目录执行。可移植内核需要 g++、OpenMP 和 C++17，Python 需要 NumPy、SciPy、PyYAML、Pillow。脚本默认使用 python3，可设置 `V8_PYTHON`。ROS 2 需先构建新增的固定长度消息并在新终端加载环境。

```bash
source scripts/env.sh
./module2_v8/run.sh verify
./module2_v8/run.sh build
./module2_v8/run.sh check
colcon build --base-paths src --packages-select arena_multi_hunav_msgs
source install/local_setup.bash
./module2_v8/run.sh check-ros
```

平台的常规 `./scripts/build.sh` 也会构建消息包。若只用离线预测，跳过消息构建和 ROS 检查。可选 `build-avx512` 仅适用于支持 AVX-512F 和 libmvec 的主机，由 ParticleBatchSDE 显式启用。两个检查使用合成观测，不启动 DDS、Isaac 或控制器，不代表完成了目标平台实车验收。

## 接入已有 ROS 2 观测

先确认没有重复的信标和观察节点，所有进程使用同一个 ROS 域及时间源。以下各行在已加载平台环境的不同终端运行。实机去掉仿真时间参数。不同地图需用 `--map-yaml` 指定与里程计对齐的地图。

```bash
./module2_v8/run.sh beacon --robots robot_1,robot_2 --ros-args -p use_sim_time:=true
./module2_v8/run.sh observer --robots robot_1,robot_2 --ros-args -p use_sim_time:=true
./module2_v8/run.sh markers --robots robot_1,robot_2 --ros-args -p use_sim_time:=true
./module2_v8/run.sh display --robots robot_1,robot_2 --ros-args -p use_sim_time:=true
```

后两行是可选的 [Foxglove 显示层](config/foxglove/module2_online.json)，默认关闭真值显示。使用 `robot_1` 至 `robot_255` 的唯一编号。同伴只传输 `PeerBeacon.msg` 的 24 字节应用载荷。

| 每台车相对话题 | 作用 |
|---|---|
| lidar/points、odom | PointCloud2、Odometry 观测，点云需满足 Helios 的安装和轴向约定 |
| cmd_vel_nav、cmd_vel_external | 当前运动命令，超时后按观测运动外推 |
| module2/beacon | 同伴运动与时效信息 |
| module2/state | 五模式后验、观察质量、20 步轨迹与半径、走廊复核 |
| module2/markers、module2/points_viz、module2/downstream、module2/corridor | 估计和降频场显示 |

## 进程内批量接口

使用 `./module2_v8/run.sh python your_consumer.py` 启动独立消费端。先按固定顺序提取同一帧的行人和机器人状态。自车在机器人数组首位，未知同伴航向填 NaN。空轨迹帧不调用批预测。按实际地图为 BatchSDE 指定 world_bounds。

```python
from arena_human_model.module_ii.online_sde import BatchSDE

sde = BatchSDE(world_bounds=(-0.5, 30.55, -0.5, 23.55))
P, V = sde.predict_batch_actions(
    [[4., 2.]], [[.2, 0.]], [0.], [[1., 2.]], [0.], [[.4, 0.]],
    actions=[[.46, 0.], [.12, 0.], [.44, .45]], particles=16, seed=412)
assert P.shape == V.shape == (3, 5, 1, 16, 20, 2)
```

两个输出维度依次是动作、模式、行人、粒子、时刻、坐标。动作单位为 m/s 与 rad/s。消费端使用同一行人顺序的五模式后验加权，避免重复加权。详见 [批预测](src/arena_human_model/arena_human_model/module_ii/online_sde.py)、[独立场计算](src/arena_module2_validation/arena_module2_validation/field.py) 和 [复核模型](src/arena_module2_validation/arena_module2_validation/encounter_risk.py)。
