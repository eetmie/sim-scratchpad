#!/usr/bin/env python3
"""Gamepad -> /excavator/command, the same topic a VLA would publish. Sim and robot.

Consumes Joy in SDL axis order. The launch file starts the driver and this mapper:
    ros2 launch scripts/sim-scratchpad/ros2/teleop.launch.py

ISO excavator layout: left stick X swing, left stick Y arm (tilt), right stick X bucket, right stick Y boom (lift).
Streams at 50 Hz, zeros when the sticks are centred or the pad is gone, so the 150 ms command timeout only
trips when this node dies. On the robot, pump permission stays with the robot's own pad.
"""

import math
import os
import sys

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy
from std_msgs.msg import Float32MultiArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sensors  # noqa: E402

# [slew, lift, tilt, scoop] <- (joy axis, scale). SDL/joy axes: 0 left X, 1 left Y, 2 right X, 3 right Y;
# left and up are +1. Scales give the old in-Kit teleop's stick directions under sensors.COMMAND_SIGN.
STICKS = ((0, 1.0), (3, -1.0), (1, 1.0), (2, 1.0))


def deadzone(value, width):
    """Zero small stick noise, then rescale so the output still spans -1..1."""
    magnitude = (abs(value) - width) / (1.0 - width)
    return 0.0 if magnitude <= 0.0 else min(magnitude, 1.0) * (1.0 if value > 0 else -1.0)


class TeleopJoy(Node):
    def __init__(self):
        super().__init__("teleop_joy")
        self.deadzone = self.declare_parameter("deadzone", 0.2).value
        if not 0 <= self.deadzone < 1:
            raise ValueError("deadzone must be in [0, 1)")
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.axes, self.stamp = None, None
        self.pub = self.create_publisher(Float32MultiArray, sensors.COMMAND_TOPIC, 1)
        self.create_subscription(
            Joy, "joy", self.on_joy, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        )
        self.create_timer(0.02, self.publish, clock=self.steady)

    def on_joy(self, msg):
        self.axes = msg.axes
        self.stamp = self.steady.now() if len(msg.axes) >= 4 and all(math.isfinite(v) for v in msg.axes[:4]) else None

    def publish(self):
        command = [0.0] * len(STICKS)
        fresh = self.stamp is not None and (self.steady.now() - self.stamp).nanoseconds < 0.5e9
        if fresh:  # joy republishes on change only; game_controller_node's autorepeat keeps it fresh
            command = [deadzone(self.axes[i], self.deadzone) * k for i, k in STICKS]
        self.pub.publish(Float32MultiArray(data=command))


def main():
    rclpy.init()
    node = TeleopJoy()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
