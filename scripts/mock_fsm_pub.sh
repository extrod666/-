#!/usr/bin/env bash
# 离线测试 mission_fsm_node 全部状态迁移的模拟指令集合（无需实车）
# 用法：先在另一个终端运行 `ros2 run disinfect_car mission_fsm_node`
#       再运行 `bash scripts/mock_fsm_pub.sh <场景>`
# 可选场景：start | line | cross | obs_slow | obs_stop | disinfect | finish | lost | estop | reset

SCENE="${1:-start}"

case "$SCENE" in
  start)
    ros2 topic pub --once /fsm/cmd std_msgs/msg/String '{data: "{\"cmd\":\"START\"}"}'
    ;;
  line)
    ros2 topic pub --once /ir_line/state std_msgs/msg/String '{data: "{\"bits\":\"0110\",\"err\":0.0,\"is_cross\":false,\"is_lost\":false}"}'
    ros2 topic pub --once /fusion/event std_msgs/msg/String '{data: "{\"event_type\":\"NONE\",\"dist_m\":2.0,\"angle_deg\":0.0,\"verified\":false}"}'
    ;;
  cross)
    ros2 topic pub --once /ir_line/state std_msgs/msg/String '{data: "{\"bits\":\"1111\",\"err\":0.0,\"is_cross\":true,\"is_lost\":false}"}'
    ;;
  obs_slow)
    ros2 topic pub --once /fusion/event std_msgs/msg/String '{data: "{\"event_type\":\"OBSTACLE\",\"dist_m\":0.48,\"angle_deg\":2.0,\"verified\":true}"}'
    ;;
  obs_stop)
    ros2 topic pub --once /fusion/event std_msgs/msg/String '{data: "{\"event_type\":\"OBSTACLE\",\"dist_m\":0.22,\"angle_deg\":0.0,\"verified\":true}"}'
    ;;
  disinfect)
    ros2 topic pub --once /fusion/event std_msgs/msg/String '{data: "{\"event_type\":\"DISINFECT_TARGET\",\"dist_m\":0.38,\"angle_deg\":-3.0,\"verified\":true}"}'
    ;;
  finish)
    ros2 topic pub --once /fusion/event std_msgs/msg/String '{data: "{\"event_type\":\"FINISH_TARGET\",\"dist_m\":0.38,\"angle_deg\":0.0,\"verified\":true}"}'
    ;;
  lost)
    ros2 topic pub -r 5 /ir_line/state std_msgs/msg/String '{data: "{\"bits\":\"0000\",\"err\":0.5,\"is_cross\":false,\"is_lost\":true}"}'
    ;;
  estop)
    ros2 topic pub --once /fsm/cmd std_msgs/msg/String '{data: "{\"cmd\":\"ESTOP\"}"}'
    ;;
  reset)
    ros2 topic pub --once /fsm/cmd std_msgs/msg/String '{data: "{\"cmd\":\"RESET\"}"}'
    ;;
  *)
    echo "未知场景: $SCENE"
    echo "可选: start | line | cross | obs_slow | obs_stop | disinfect | finish | lost | estop | reset"
    exit 1
    ;;
esac
