# Multi-Robot Crowd Navigation

基于 Arena-Rosnav 5、Isaac Sim 5.1 和 ROS 2 Humble 的多机器人行人环境导航平台。
本仓库从 `arena5_multi_ws` 提取全部已跟踪核心源码，提供独立构建的多机 overlay、
Nav2 导航、控制守护、同伴机器人代价地图、多机器人社会力后端及动态行人心理模型。

项目采用一个 Isaac Sim 进程、共享 `/clock` 和 `map`，每台 Jackal 使用独立的
`robot_N` 命名空间、odometry、TF 和雷达话题。Nav2场景可选择NavFn Dijkstra或A*，
局部控制使用DWB；external场景接受独立速度输入。最新十四人展示和SCARED专项使用外部
机器人刺激控制，不启动Nav2/DWB。当前未实现集中式多机器人路径协调、预约调度或死锁消解。

2026-12-17 新增 [Module III v1 五模式 RKHS 人群场](module3_v1/README.md)，源提交 `3c7419c`。
提供走廊人数、通行负担和遮挡残差估计，包含两种对照方法及[离线结果与适用范围](module3_v1/evidence/RESULT.md)。
独立运行，平台默认启动和控制保持原样。

2026-12-15 新增 [Module II v8 运行核心](module2_v8/README.md)，源提交 `e1a1dc5`。
独立入口支持 Helios 5515 点云跟踪、五模式估计、2 秒轨迹预测和走廊复核。
默认启动方式保持不变。需要外部提供兼容的 3D 点云。复核结果仅作研究提示，不用于放行或自动控制。

平台基线：2026-11-06同步源码 `4db438a`，模型仍注册为 `sis_cf_v2`（2.1）。
包括SCARED专项、免疫/静态/玩闹专项，以及重构十四人外部速度展示。
玩闹者支持运动方向/TTC风险与有限注意，前向占位上限10秒；可视化六类中IMPASSIVE
是固定类型显示，数据层仍为REGULAR。[最新展示说明](docs/EXPRESSIVE_PSYCHOLOGY_20261105.md)。
人群反应验收默认记录低人机净距及后续响应；导航结果与模型有效性分开解释，历史strict报告保留。

2026-11-02 心理状态可视化开发版本，源快照 `86db90a`。
新增 Isaac 场景标签/刺激箭头与 Foxglove 心理曲线、状态和轨迹布局，分别以
`crowd_viz:=true`、`isaac_overlay:=true` 启用；默认关闭。
[可视化使用与恢复](docs/CROWD_VISUALIZATION.md)及[实际验证与已知限制](evidence/crowd_visualization/README.md)。
功能和兼容性检查已有通过记录；最终版30分钟移动导航及完整性能对照尚未通过。

历史 V2：2026-10-29 同步开发快照 `b5d931c`。十四人场景包含心理免疫、静态障碍响应、
惊讶停步观察、少量玩闹式前向占位，以及受保护的原任务恢复。
[V2设计与使用](docs/DYNAMIC_PSYCHOLOGY_V2.md)、[三个种子实际验收与对照边界](docs/DYNAMIC_PSYCHOLOGY_V2_VALIDATION_20261028.md)、
[参数台账与数据接口](docs/PSYCHOLOGY_V2_DATA.md)。

2026-10-26 同步开发快照 `f170bc7`，包括独立八人动态心理多目标场景和同步仿真停顿恢复。
模型方程与行为切换见[详细说明](docs/CROWD_PSYCHOLOGY_MODEL_EXPLAINED.md)，
八人场景与既有实测边界见[场景说明](docs/PSYCHOLOGY_MULTIGOAL_20261022.md)。

## 核心功能

- 配置驱动的单机、双机和四机启动，以及八机容量探测场景。
- 每台机器人的 Nav2 / 外部速度控制模式、命令守护、急停及取消隔离。
- Isaac 理想 D6 底盘、统一仿真时间、规范化雷达和角色实际位姿观测。
- 同伴机器人占据层：过滤自身机器人并处理过期同伴观测。
- `legacy_hunav`：保留原 HuNav 普通行人与六行为模式，以 `robot_1` 为社会参考。
- `multi_sfm`：使用同一时间快照中的全部机器人影响普通行人，并同步积分。
- 逐对人机 FOV：默认总视野 200°、每侧 10° 过渡；近距离物理排斥在所有方位有效。
- 多目标行人路线：支持循环与往返，心理干预期间暂停任务，结束后返回原路线。
- `sis_cf_v1` 双通道心理模型：机器人刺激 → 好奇/恐惧激活与局部传播 → 行为变化 → 运动反馈。
- 心理模型扩展协议、候选状态回滚和健康心跳；保留 `noop` 与原 v1 社会力接口。
- WebRTC / Foxglove 可视化、轨迹对比、故障注入和运行指标采集工具。
- 独立只读心理显示节点：实际/核心位置、C/F/S激活、行为标签及焦点行人刺激箭头；保留各自仿真时间戳。
- 独立恐惧压力/礼让/身体视野诊断协议，以及免疫、静态障碍响应和双人玩闹展示。
- 玩闹者运动风险、有限注意、10秒占位与受保护回归；低净距观测和失败结果完整保留。

## 源码结构

| 路径 | 内容 |
|---|---|
| `src/arena_isaac/` | Isaac 场景、机器人、行人、传感器与时钟桥接 |
| `src/arena_multi_bringup/` | 多机 launch、场景管理、Nav2 配置与行为树 |
| `src/arena_multi_control/` | 控制守护、任务 CLI、场景解析与轮子可视化 |
| `src/arena_peer_costmap/` | Nav2 同伴机器人占据插件 |
| `src/arena_multi_hunav/` | HuNav 适配、共同时间快照和心理模型接口 |
| `src/arena_multi_hunav_core/` | C++ 社会力计算服务、基准、固定版 LightSFM |
| `src/arena_multi_hunav_msgs/` | 多机社会力服务与消息接口 |
| `src/arena_crowd_visualization/` | 独立显示节点、Foxglove布局和有界缓存 |
| `src/arena_crowd_visualization_msgs/` | 心理状态、刺激和运动显示消息 |
| `src/arena_people_msgs/`、`src/isaacsim_msgs/` | Isaac 行人和场景消息源码 |
| `config/` | 场景、行人、地图、世界、URDF 和任务配置 |
| `scripts/` | 构建、运行、清理、验证与发布工具 |
| `docs/`、`baseline/` | 接口、运行手册、版本和 underlay 保护清单 |
| `evidence/` | 历史报告与紧凑轨迹对比数据 |

## 环境与依赖

当前部署基于 Linux、NVIDIA GPU、Isaac Sim **5.1**、ROS 2 **Humble** 和
Nav2 **1.1.18**，ROS 与 Isaac Python 均使用 **3.11**。启动脚本默认要求所选 GPU
至少有 **8192 MiB 空闲显存**，这是启动检查阈值。

本仓库是多机 overlay，依赖已经构建的稳定 Arena5 underlay。现有主机使用：

- underlay：`/home/lpc/workspace/arena5_ws`
- ROS 环境：underlay 内的 `.conda/arena_ros`
- Isaac 环境：`/home/lpc/miniforge3/envs/isaaclab`

underlay 提供 `arena_humble_compat`、HuNav 消息/服务、Foxglove、Nav2 及原始消息包。
构建脚本复用 underlay 的 `arena_people_msgs` 和 `isaacsim_msgs`，不重复构建它们。
源码归档和恢复资料见配套仓库
[social-nav-x](https://github.com/lpc-robotics/social-nav-x/tree/3bc75dc4015bf6dd93277c312d7e0aef4ece6fab)。
该归档不包含 Conda 环境、Isaac 安装或已构建的 underlay。

`scripts/env.sh` 根据自身位置定位多机仓库，默认加载稳定 underlay 的环境。
`scripts/verify_baseline.py` 仍按 `baseline/stable_underlay.json` 中记录的原始路径、
Git 状态及文件哈希核验 underlay。因此修改 `ARENA_STABLE_WS` 本身不足以迁移基线；
在新主机使用前，应先恢复并核对匹配的 underlay 布局。不要为绕过失败直接刷新基线。

## 构建

以下示例适用于已准备好上述 underlay 的主机：

```bash
git clone https://github.com/lpc-robotics/multi-robot-crowd-nav.git
cd multi-robot-crowd-nav
source scripts/env.sh
python scripts/verify_baseline.py
scripts/build.sh
scripts/validate_offline.sh
```

构建产物写入当前仓库的 `build/`、`install/`、`log/`。启动前必须完成构建。
`validate_offline.sh` 还需要已构建的 C++ 测试程序和 ROS 消息类型。

## 启动场景

在仓库根目录执行：

```bash
source scripts/env.sh
# 双机独立 Nav2
GPU_ID=3 scripts/run_multirobot.sh config/scenarios/two_robots_dijkstra.yaml
# 或双机 + 六名普通行人的多机器人社会力场景
GPU_ID=3 scripts/run_multirobot.sh config/scenarios/two_robots_multi_sfm_6_nav2.yaml
```

每次选择一个场景；省略 `GPU_ID` 时自动选择空闲显存最多的 GPU。
常用场景及当前配置速度如下：

| 场景文件（`config/scenarios/`） | 用途 | 线速度 / 角速度上限 |
|---|---|---|
| `one_robot.yaml` | 单机 smoke | 0.5 m/s / 1.0 rad/s |
| `two_robots_dijkstra.yaml`、`two_robots_astar.yaml` | 双机导航算法对照 | 0.5 / 1.0 |
| `two_robots_external.yaml` | 双机外部控制 | 0.5 / 1.0 |
| `four_robots.yaml` | 四机独立导航 | 0.5 / 1.0 |
| `two_robots_hunav_regular.yaml`、`two_robots_hunav_six.yaml` | 原 HuNav 接入 | 0.5 / 1.0 |
| `two_robots_multi_sfm_1_nav2.yaml` | 双机 + 一名普通行人 | 0.5 / 1.0 |
| `two_robots_multi_sfm_6_nav2.yaml` | 双机 + 六名普通行人 | 0.26 / 1.0 |
| `two_robots_multi_sfm_6_multigoal_nav2.yaml` | 双机 + 六人多目标路线 | 0.26 / 1.0 |
| `two_robots_multi_sfm_6_multigoal_psychology_nav2.yaml` | 双机 + 六人动态心理与多目标路线 | 0.26 / 1.0 |
| `two_robots_multi_sfm_8_multigoal_psychology_nav2.yaml` | 双机 + 八人独立四点路线与动态心理 | 0.26 / 1.0 |
| `two_robots_multi_sfm_14_multigoal_psychology_v2_nav2.yaml` | 最新十四人展示：双机external序列，保留历史文件名 | 1.0 / 1.0 |
| `two_robots_multi_sfm_14_multigoal_psychology_v2_control_nav2.yaml` | 历史V2禁用挡路对照，按历史配置使用 | 0.26 / 1.0 |
| `two_robots_multi_sfm_1_external.yaml`、`two_robots_multi_sfm_6_external.yaml` | 普通行人 + 外部控制 | 0.5 / 1.0 |
| `one_robot_multi_sfm_6_scared_intrusive_external.yaml`、`one_robot_multi_sfm_6_scared_body_fov_external.yaml` | 恐惧压力与200°身体视野诊断 | 0.8 / 1.0 |
| `one_robot_multi_sfm_6_scared_considerate_external.yaml` | 礼让对照；协议最高速度0.15m/s | 场景限幅0.5 / 1.0 |
| `one_robot_multi_sfm_1_immune_v2_nav2.yaml`、`one_robot_multi_sfm_1_static_v2_nav2.yaml` | 心理免疫及静态障碍响应专项 | 0.26 / 1.0 |
| `one_robot_multi_sfm_2_playful_v2_nav2.yaml` | 13/14号错峰玩闹，仍为Nav2专项 | 0.1 / 1.0 |
| `eight_robots_capacity.yaml` | 八机容量探测 | 0.5 / 1.0 |

默认开发端口为 WebRTC TCP/UDP `49130/48030`、Foxglove `8795`，ROS domain 为
`71`。通过 `ARENA_WEBRTC_IP`、`ARENA_WEBRTC_SIGNAL_PORT`、`ARENA_WEBRTC_MEDIA_PORT`、
`ARENA_FOXGLOVE_PORT` 和 `ROS_DOMAIN_ID` 覆盖配置。
可用 `LIVESTREAM=false FOXGLOVE=false` 关闭可视化：

```bash
LIVESTREAM=false FOXGLOVE=false scripts/run_multirobot.sh config/scenarios/two_robots_dijkstra.yaml
```

开启 WebRTC 时 NVIDIA 可能生成 `NvStreamer-*.etli` 诊断文件；已设置 Git 忽略。
部署版 `scripts/delivery/` 使用原主机的固定 release 路径和端口；新构建请使用上面的
`scripts/run_multirobot.sh`。Windows 连接说明见 [WINDOWS_VISUALIZATION.md](docs/WINDOWS_VISUALIZATION.md)。

## 任务与控制

动态心理场景使用一条命令启动；追加 `auto_demo:=true` 自动执行三轮双机目标：

```bash
./scripts/run_multirobot.sh config/scenarios/two_robots_multi_sfm_6_multigoal_psychology_nav2.yaml auto_demo:=true
# 八人独立多目标心理场景
./scripts/run_multirobot.sh config/scenarios/two_robots_multi_sfm_8_multigoal_psychology_nav2.yaml auto_demo:=true
```

上面六人/八人的Nav2场景去掉 `auto_demo:=true` 则由人工发送目标。
自动脚本只提供机器人目标或速度刺激；行人心理、传播和行为均由模型计算。常用入口见 [command.txt](command.txt)，
模型、参数和适用范围见 [动态心理开发文档](docs/DYNAMIC_PSYCHOLOGY.md)。

最新十四人入口保留历史文件名，内部为双机外部速度序列。Windows 保持 Server `10.16.205.165`、Signal `49100`、
Stream `47998`；Linux 可用以下命令显式固定人工连接端口：

```bash
ARENA_WEBRTC_IP=10.16.205.165 \
ARENA_WEBRTC_SIGNAL_PORT=49100 \
ARENA_WEBRTC_MEDIA_PORT=47998 \
ARENA_FOXGLOVE_PORT=8765 \
LIVESTREAM=true \
./scripts/run_multirobot.sh config/scenarios/two_robots_multi_sfm_14_multigoal_psychology_v2_nav2.yaml auto_demo:=true crowd_viz:=true isaac_overlay:=true
```

最新十四人去掉 `auto_demo:=true` 后，向 `/robot_1/cmd_vel_external` 和
`/robot_2/cmd_vel_external` 提供算法速度；该入口不接收Nav2导航任务。不要同时向同一机器人
启动两组控制器。历史V2对照与最新expressive布局不同，不可直接混作同条件配对。

```bash
# 有界恐惧压力：1号采用显式持续注意条件
./scripts/run_multirobot.sh config/scenarios/one_robot_multi_sfm_6_scared_intrusive_external.yaml auto_demo:=true crowd_viz:=true isaac_overlay:=true viz_focus_id:=1
# 感知诊断：200°身体视野允许出现未触发SCARED的结果
./scripts/run_multirobot.sh config/scenarios/one_robot_multi_sfm_6_scared_body_fov_external.yaml auto_demo:=true crowd_viz:=true isaac_overlay:=true viz_focus_id:=1
# 原Nav2双人玩闹专项
./scripts/run_multirobot.sh config/scenarios/one_robot_multi_sfm_2_playful_v2_nav2.yaml auto_demo:=true crowd_viz:=true isaac_overlay:=true viz_focus_id:=13
```

详细对照、参数与边界见[SCARED专项](docs/SCARED_STIMULUS_20261103.md)、
[免疫/静态/玩闹专项](docs/V2_SPECIALISTS_20261105.md)及[验收口径](docs/CROWD_RESPONSE_ACCEPTANCE_20261105.md)。

八人 V1 同样支持两个显示开关。只看 Foxglove 时使用 `crowd_viz:=true isaac_overlay:=false`。
Foxglove 导入 `config/foxglove/crowd_visualization.json`；用布局变量 `person` 选择曲线，
用 `ros2 param set /crowd_visualizer focus_id 14` 切换箭头焦点。
实际动画数据最多10Hz、心理量/图形最多5Hz；缺失不填零，V1惊讶量标记不可用。
录包/回放与时间域说明见[可视化说明](docs/CROWD_VISUALIZATION.md)。

各场景的人工入口由 `control_mode` 决定：Nav2发送目标，external发送速度。
潜变量与参数为未拟合的工程模型；当前主参数台账145项，89项列为未来拟合候选。数据导出保留核心、机器人观测和实际显示来源，
记录未触发、提前退出、失败及缺失；潜变量不能充当真人心理测量。

在第二个终端进入同一仓库并加载环境：

```bash
source scripts/env.sh
multi_nav_goal robot_1 12.0 3.0 0.0
multi_nav_waypoints robot_2 12.0,7.0,0.0 3.0,7.0,3.14159
multi_nav_cancel robot_1
ros2 service call /robot_1/emergency_stop std_srvs/srv/SetBool '{data: true}'
```

external 场景通过 `/{robot_N}/cmd_vel_external` 输入速度；Nav2 场景忽略该输入。
停止当前工作区登记的运行实例：

```bash
scripts/cleanup.sh
```

## 测试与历史证据

当前开发版本通过 227 项 Python、32 项 C++ 测试，以及场景/地图/Nav2、HuNav
配置、环境重复加载、underlay 与固定版 LightSFM 检查。构建后使用
`scripts/validate_offline.sh` 执行完整离线流程。详细运行测试和指标命令见
[RUNBOOK.md](docs/RUNBOOK.md)。

2026-11-06发布保留最新表达性心理模型的实际证据：十四人场景在源码6092b25、种子11下
完成134秒机器人协议，13/14号实际前向占位10.00/9.95秒；普通1号自然出现SCARED，F峰值0.664。
双人Nav2专项约283.6秒仿真，实际占位10.05/10.00秒，主动侧让并恢复任务。
十四人14号有记录的yield_timeout后恢复任务，不改记为完成侧让。上述为固定配置单种子短时展示，
不是多种子、30分钟耐久或真人拟合。免疫专项完整运行的健康超时仍未解决，原失败记录保持失败。
默认record策略保留低人机净距及后续行为，strict可复现旧门槛；控制器看门狗、原物理约束
及人际/墙体检查保持。SCARED协议自身0.18m停止条件独立保留。本次仅重建和离线核验，不重跑GPU。

2026-11-02 可视化发布重建9个overlay包并执行离线回归。原可视化记录中，14人静止机器人
Isaac显示/双端显示各通过600秒，显示节点平均CPU为单核的7.57%/7.59%。SceneView更新耗时
不是完整仿真帧耗时。最终功能源码的30分钟移动机器人检查中止，关闭显示基线也不可用，
不能据此宣称完整耐久/性能矩阵通过或计算可视化导致的RTF下降。
历史V2本身的三个种子通过记录保留原适用范围；本次不重跑GPU仿真。

2026-10-29 V2 同步包含原开发工作区的种子11/12/13完整演示与独立对照记录。
种子11通过1800.045秒墙钟、1067.975秒仿真；种子12/13分别通过1386.915/1405.847秒墙钟。
两个玩闹者在三种子中均自然完成惊讶→好奇→前向占位→任务恢复链。
禁用挡路对照采用独立范围验收，原通用探针的失败报告仍保留；单次异步配对仿真不作统计因果结论。
详细净距、显示误差、失败迭代和解释边界见[V2实际验收](docs/DYNAMIC_PSYCHOLOGY_V2_VALIDATION_20261028.md)。

2026-10-26 同步新增：开发工作区双机八人运行600.055秒墙钟、385.825秒仿真通过，
六个Nav2目标成功，最小人机/人际净距0.297153/0.128074米，最大显示误差0.052503米。
该八人记录使用GPU1并关闭流媒体/Foxglove，不能用作可视化开启的耐久证明。
六人停顿恢复记录见[修复说明](docs/RUNTIME_RECOVERY_20261020.md)：人工两秒及自然约0.81秒
同步停顿后恢复，600.387秒墙钟运行及六个目标通过，用户确认可视化运动正常。
本次发布只重建和离线复查，原GPU证据和历史摘要保持原样。

2026-10-14 同步开发版本 `b182903`，包含多目标路线和双通道 SIS 型动态心理实现。
2026-10-13 原开发工作区的双机六人 Isaac 验收完成 1800.050 秒墙钟（957.425 秒仿真），
最小人机/人际净距为 0.290389/0.386764 米，最大显示误差 0.037520 米，零失败。
六个 Nav2 目标全部成功；约190.4秒仿真时间之后继续检查心理恢复及路线运行。
验收使用 GPU3、指定 CPU 亲和性并关闭流媒体/Foxglove；仅适用于所记录的配置和条件。
本次仓库同步不重新声明 GPU 验收；导入文件对应关系及本仓库复查见
[SOURCE_IMPORT.md](SOURCE_IMPORT.md)。模型参数为工程假设，尚未用真人数据标定。

2026-10-07 更新将近距离项与 `space_scale` 解耦，新增
`robot_fov_deg` / `robot_fov_fade_deg` 服务参数，并保留零速行人的步前朝向。
视野只影响每对人机的社会项；物理近距离项不受视野或心理倍率缩放。
详细参数合同见 [MULTI_SFM.md](docs/MULTI_SFM.md)，构建、21 项 C++ 测试、
120 组 CPU 轨迹和 5 项隔离 ROS 服务测试的开发记录见
[近距离与 FOV 验证](evidence/near_fov_20261007/README.md)。本轮开发记录未包含
新的 Isaac/GPU 场景验收。

在本仓库完成构建后，复现 CPU 力扫描时用初始源码提交作为基线：

```bash
source scripts/env.sh
python evidence/near_fov_20261007/run.py --baseline-ref 5c0bfe86b7d9254f09b9ea92535b924f25e5d2a3
```

开发记录中的 `backup-near-fov-20261007` 标签及完整工作区备份属于原开发仓库；
本仓库的初始提交提供相同的更新前 core 源码。

已有 GPU 记录覆盖原平台的 1/2/4 机器人场景；八机记录显示容量限制，不能视为
通过导航验收。多 SFM 的既有验收范围是两台机器人、1/6 名普通行人及当时
`0.26 m/s` 的速度配置。后续修改为 `0.5 m/s` 的场景需独立核验，不能直接沿用旧结果。

验收源码摘要和历史证据保持原样。复制源码和发布本仓库不会刷新 GPU 验收；
`verify_multi_sfm_release.py` 会拒绝源码摘要不匹配的旧记录。相关资料：

- [多 SFM 架构与运动/时间合同](docs/MULTI_SFM.md)
- [接口定义](docs/INTERFACES.md)
- [动态心理实施计划](docs/DYNAMIC_PSYCHOLOGY_PLAN.md)
- [动态心理复查与重构记录](docs/DYNAMIC_PSYCHOLOGY_REVIEW_20261013.md)
- [动态心理验收证据与图表](evidence/dynamic_psychology_20261012/README.md)
- [多目标路线验收](evidence/multigoal_20261010/README.md)
- [原平台 GPU 记录](evidence/VALIDATION.md)
- [多 SFM 历史证据](evidence/multi_sfm/README.md)
- [八机容量报告](docs/EIGHT_ROBOT_CAPACITY_REPORT.md)
- [源码导入说明](SOURCE_IMPORT.md)

## 授权与来源

包级授权按各 `package.xml` 和保留的上游声明执行。私有拷贝的 LightSFM 保留
[BSD-3-Clause LICENSE](src/arena_multi_hunav_core/vendor/lightsfm/LICENSE) 和
[固定来源清单](src/arena_multi_hunav_core/vendor/lightsfm/SOURCE.json)。
本仓库导入不改变上游或既有源码授权。
