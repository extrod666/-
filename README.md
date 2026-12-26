# MentorPi 智能循迹消杀小车（ROS 2）

基于 **MentorPi（树莓派 5 + STM32F4 + ROS 2）** 的课程设计项目：在不修改/增加硬件的前提下，实现 **4 路红外自主循迹、二维激光雷达避障、单目摄像头 OpenCV 标识识别与激光/视觉双向校核、延时模拟消杀与三色 LED 状态指示**，并拓展 **Web 实时监控仪表盘与 CSV 数据报告导出**。

---

## 一、三目录清爽结构与文件所有权

仓库根目录只保留 **`src/`**（核心代码）、**`scripts/`**（调试脚本）、**`docs/`**（文档与数据），结构天然对齐标准 ROS 2 工作空间：

| 路径 | 负责板块 / 角色 | 功能说明 |
| :--- | :--- | :--- |
| `README.md` | 组长 | 项目说明、目录功能表、启动入口（最终压缩包必附） |
| `.gitignore` | 组长 | 屏蔽 `build/install/log`、缓存与视频/录包/镜像等大文件 |
| `src/disinfect_car/package.xml` | 板块 D（统一维护） | ROS 2 包依赖清单 |
| `src/disinfect_car/setup.py` / `setup.cfg` | 板块 D（统一维护） | 节点 `console_scripts` 注册表与资源安装 |
| `src/disinfect_car/config/params.yaml` | 公用（改动需群内同步） | PID、雷达减速/停车距、消杀延时、冷却时间等核心参数 |
| `src/disinfect_car/config/color_hsv.yaml` | 板块 B 专管 | 消杀立牌（蓝）与终点立牌（紫）HSV 阈值，独立拆分防冲突 |
| `src/disinfect_car/launch/disinfect.launch.py` | 板块 D 专管 | 一键拉起自研节点的总启动入口 |
| `src/disinfect_car/disinfect_car/topics.py` | 接口契约（冻结后少改） | 集中定义全部 Topic 名、状态/事件常量与 RGB 颜色常量 |
| `src/disinfect_car/disinfect_car/nodes/ir_line_node.py` | 板块 A 专管 | 4 路红外抽象（`sim/gpio/i2c`）、防抖、偏差、路口/丢线 |
| `src/disinfect_car/disinfect_car/nodes/vision_marker_node.py` | 板块 B 专管 | OpenCV HSV 色块 + 矩形度识别、方位角估算、调试图输出 |
| `src/disinfect_car/disinfect_car/nodes/perception_fusion_node.py` | 板块 C 专管 | 雷达前向扇区测距 + 视觉/雷达双向三态校核 |
| `src/disinfect_car/disinfect_car/nodes/mission_fsm_node.py` | 板块 D 专管 | P1~P5 严格优先级状态机、消杀延时与冷却锁、底盘/RGB/蜂鸣器 |
| `src/disinfect_car/disinfect_car/nodes/web_dashboard_node.py` | 板块 D+ 专管 | 20 分拓展：CSV 日志自动记录 + Web 实时监控仪表盘预留接口 |
| `scripts/test_ir_hardware.py` | 板块 A | Day 1 实车核查 4 路红外接线与电平极性的测试脚本 |
| `scripts/tune_hsv.py` | 板块 B | 现场光照下 OpenCV 滑动条标定 HSV 阈值工具 |
| `scripts/mock_fsm_pub.sh` | 板块 D | 离线发送模拟 Topic 测试全部状态机跳转的命令脚本 |
| `scripts/plot_report_data.py` | 板块 D+ | 读取 `docs/data/*.csv` 一键生成高清曲线图到 `docs/report_assets/` |
| `docs/hardware_check_day1.md` | 全员 | Day 1 实车硬件核查登记表（必填） |
| `docs/topic_contract.md` | 全员 | Day 2 冻结版 Topic 与 JSON 字段说明书 |
| `docs/data/` | 全员 | 轻量跑车实验 CSV 日志 |
| `docs/report_assets/` | 全员 | 课程设计报告精选插图（`rqt_graph`、偏差曲线等） |

---

## 二、4 人分支协作规范

- **`main`（受保护主线）**：只保留可编译、可跑通的稳定代码；第 5 步联调连续 5 圈零失误后立即打标签 `v1.0-base-80pts` 封存保底版。
- **个人开发分支**（平时只在自己的分支提交，自测通过后在 GitHub 发起 Pull Request 合并至 `main`）：
  - 板块 A：`feat/ir-line`
  - 板块 B：`feat/vision`
  - 板块 C：`feat/fusion`
  - 板块 D / D+：`feat/fsm-web`
  - 进阶绕障冲刺（独立隔离）：`feat/obstacle-detour`

### 日常 3 步口诀

```bash
# 1. 开工前同步主线最新代码并切回自己的分支
git checkout feat/ir-line
git pull origin main

# 2. 完成一个小功能后提交并推送
git add .
git commit -m "feat(ir): 完成四路红外防抖与路口判定"
git push origin feat/ir-line

# 3. 自测通过后在 GitHub 网页发起 PR 合并进 main
```

Commit 前缀统一：`feat` 新功能 / `fix` 修 Bug / `tune` 调参 / `docs` 文档。

---

## 三、编译与启动入口

### 1. 部署到 MentorPi 树莓派 5（Docker 容器内）

```bash
# 1) 停掉官方开机自启服务（防止抢占底盘/相机）
~/.stop_ros.sh

# 2) 将本仓库中的 src/disinfect_car/ 放入容器工作空间 /home/ubuntu/ros2_ws/src/
#    （在宿主机终端执行，替换 <容器ID> 为 docker ps 查到的 ID）
docker cp src/disinfect_car <容器ID>:/home/ubuntu/ros2_ws/src/

# 3) 进入容器并仅编译 disinfect_car（不要全量重编官方包）
docker exec -it -u ubuntu -w /home/ubuntu <容器ID> /bin/bash
cd /home/ubuntu/ros2_ws
colcon build --packages-select disinfect_car
source install/setup.bash   # 若默认终端是 zsh 则改为 setup.zsh
```

### 2. 启动方式

```bash
# 先确认官方底层驱动已启动（底盘、激光雷达、相机），例如另开终端：
ros2 launch controller controller.launch.py

# 一键启动本项目全部节点（可在末尾加 enable_web:=false 关闭 Web/日志节点）
ros2 launch disinfect_car disinfect.launch.py

# 或单独运行某个节点调试：
ros2 run disinfect_car ir_line_node
ros2 run disinfect_car vision_marker_node
ros2 run disinfect_car perception_fusion_node
ros2 run disinfect_car mission_fsm_node
ros2 run disinfect_car web_dashboard_node
```

### 3. 在 VMware 虚拟机中离线编译与测试

本仓库本身已采用标准 `src/` 工作空间布局，在仓库根目录直接执行即可：

```bash
colcon build --packages-select disinfect_car
source install/setup.bash
ros2 run disinfect_car mission_fsm_node
# 另开终端离线模拟全部状态跳转：
bash scripts/mock_fsm_pub.sh start
bash scripts/mock_fsm_pub.sh disinfect
```
