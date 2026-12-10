source /opt/ros/humble/setup.bash
source "$HOME/em_robot/em_robot_moveit2/install/local_setup.bash"
export ROS_DOMAIN_ID=41 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/em_robot/em_bt_ws/src/cyclonedds_orin.xml"
