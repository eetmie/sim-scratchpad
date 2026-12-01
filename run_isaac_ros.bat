@echo off
setlocal
cd /d "%~dp0" || exit /b 1

set "ISAAC_SITE=C:\IsaacLab\.venv\Lib\site-packages"
set "ISAAC_JAZZY=%ISAAC_SITE%\isaacsim\exts\isaacsim.ros2.core\jazzy"

set "ROS_DISTRO=jazzy"
set "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
set "ROS_DOMAIN_ID=42"
set "ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET"
set "FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA"
set "ROS_LOCALHOST_ONLY="

set "PATH=%ISAAC_JAZZY%\lib;%PATH%"
set "PYTHONPATH=%ISAAC_SITE%;%ISAAC_JAZZY%\rclpy"

set "KAIVURI_REPO=%USERPROFILE%\Documents\kaivuriprokkis"
set "HYDRAULIC_ACTUATOR_REPO=%USERPROFILE%\Documents\Isaac-hydraulic-actuator"

uv run --project C:\IsaacLab --extra isaacsim python .\launch_3dgs.py --ros --mode gamepad --ros-cameras --headless
exit /b %errorlevel%
