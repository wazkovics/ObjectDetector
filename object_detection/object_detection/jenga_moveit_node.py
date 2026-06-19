#!/usr/bin/env python3
"""
Jenga Combined Pick Node
========================
State machine:
  D405_TRACKING  → Robot follows 3D poses from the D405 depth camera.
                   Motion is callback-driven (reacts immediately to each new
                   pose) rather than waiting for the worker tick.
                   Transitions to ESP32_TRACKING when the ESP32-CAM starts
                   detecting the block.

  ESP32_TRACKING → Waist joint is nudged left/right using the ESP32-CAM
                   centring offset.  Transitions to GRASPING immediately
                   on the first reading where the block is centred —
                   no confirmation counter.

  GRASPING       → Blocking pick sequence with live ESP32 waist nudges
                   applied before each motion step so the arm tracks the
                   block even while descending:
                     1. Open gripper
                     2. Hover  (waist nudged)
                     3. Descend (waist nudged)
                     4. Close gripper
                     5. Lift
                   Node idles in DONE state afterwards.

  DONE           → Pick complete, node does nothing further.
"""

import math
import time
from collections import deque
from enum import Enum, auto
from threading import Thread, Lock

import rclpy
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from geometry_msgs.msg import PoseArray, PoseStamped
from std_msgs.msg import Float32

from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_pose_stamped  # noqa: F401

from pymoveit2 import MoveIt2

# ──────────────────────────────────────────────────────────────────────────────
# State machine
# ──────────────────────────────────────────────────────────────────────────────

class State(Enum):
    D405_TRACKING  = auto()
    ESP32_TRACKING = auto()
    GRASPING       = auto()
    DONE           = auto()


# ──────────────────────────────────────────────────────────────────────────────
# Tunable constants
# ──────────────────────────────────────────────────────────────────────────────

WORKER_PERIOD = 0.1                     # seconds (10 Hz)

ESP32_VISIBILITY_TIMEOUT = 0.3          # seconds

# How small the ESP32 offset must be to immediately trigger a grasp
ESP32_CENTRED_THRESHOLD  = 0.08         # normalised pixel units

# Waist tracking gains / limits
WAIST_GAIN      = 0.45                  # rad per unit offset
WAIST_MIN_DELTA = 0.03                  # ignore tiny deltas
WAIST_LIMIT     = 1.5                   # +/- rad

ESP32_SMOOTH_WINDOW = 2

# Gripper joint targets  (right_finger, left_finger)
GRIPPER_OPEN  = [-0.037,  0.037]
GRIPPER_CLOSE = [-0.017,  0.017]

# Tracking pose (D405 phase + ESP32 waist nudge phase)
ARM_SHOULDER    = -1.2043
ARM_ELBOW       =  0.8378
ARM_WRIST_ANGLE =  0.8727               # 50 degrees — camera always faces block
ARM_WRIST_ROT   =  0.0

Z_D405_TRACKING_HEIGHT = 0.09

# Grasp sequence joint configs
ARM_SHOULDER_HOVER = -1.2043            # approach / lift height
ARM_ELBOW_HOVER    =  0.9948

ARM_SHOULDER_GRASP = -0.4712            # descend to block height
ARM_ELBOW_GRASP    =  0.6283

ARM_SHOULDER_LIFT  = -1.2043            # same as hover
ARM_ELBOW_LIFT     =  0.9948

D405_MOVE_MIN_DIST = 0.005   # metres — ignore jitter smaller than 5 mm
D405_MOVE_MIN_INTERVAL = 0.5 # seconds — don't send faster than 2 Hz

# ──────────────────────────────────────────────────────────────────────────────
# Node
# ──────────────────────────────────────────────────────────────────────────────

class JengaCombinedNode(Node):

    def __init__(self):
        super().__init__("jenga_combined_node")

        self._state      = State.D405_TRACKING
        self._state_lock = Lock()

        self._block_x: float | None = None
        self._block_y: float | None = None
        self._block_z: float | None = None

        self._esp32_history    = deque(maxlen=ESP32_SMOOTH_WINDOW)
        self._esp32_last_msg_t = 0.0
        self._waist_current    = 0.0

        self.tf_buffer   = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.moveit2 = MoveIt2(
            node=self,
            joint_names=["waist", "shoulder", "elbow",
                         "wrist_angle", "wrist_rotate"],
            base_link_name="px150/base_link",
            end_effector_name="px150/ee_gripper_link",
            group_name="interbotix_arm",
            use_move_group_action=True,
        )

        self.moveit2_gripper = MoveIt2(
            node=self,
            joint_names=["right_finger", "left_finger"],
            base_link_name="px150/base_link",
            end_effector_name="px150/ee_gripper_link",
            group_name="interbotix_gripper",
            use_move_group_action=True,
        )

        self.create_subscription(PoseArray, "/jenga/poses_3d",
                                 self._d405_callback,  10)
        self.create_subscription(Float32,   "/esp32/detected_jenga_offset_x",
                                 self._esp32_callback, 10)

        self._worker = Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

        self.get_logger().info("Jenga Combined Node ready")

        time.sleep(4)
        self._send_gripper("open")
        self._last_move_x: float | None = None
        self._last_move_y: float | None = None
        self._last_move_t: float = 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # ROS callbacks
    # ─────────────────────────────────────────────────────────────────────────

    def _d405_callback(self, msg: PoseArray):
        if not msg.poses:
            return

        stamped        = PoseStamped()
        stamped.header = msg.header
        stamped.pose   = msg.poses[0]

        try:
            transformed = self.tf_buffer.transform(
                stamped, "px150/base_link", timeout=Duration(seconds=1.0)
            )
        except TransformException as e:
            self.get_logger().warn(f"TF failed: {e}")
            return

        # Always store regardless of state so grasp sequence always has a position
        self._block_x = transformed.pose.position.x
        self._block_y = transformed.pose.position.y
        self._block_z = transformed.pose.position.z

        # Motion commands only in D405_TRACKING state
        with self._state_lock:
            if self._state != State.D405_TRACKING:
                return

        if (time.time() - self._esp32_last_msg_t) < ESP32_VISIBILITY_TIMEOUT:
            self.get_logger().info(
                "ESP32-CAM sees block - handing waist control to ESP32"
            )
            with self._state_lock:
                self._state = State.ESP32_TRACKING
            return

        # ── Throttle: only send a motion command if position shifted enough
        #             or enough time has elapsed since the last command ─────────
        x, y, z = self._block_x, self._block_y, self._block_z  # type: ignore[assignment]
        now = time.time()

        moved_far_enough = (
            self._last_move_x is None or
            math.hypot(x - self._last_move_x, y - self._last_move_y) > D405_MOVE_MIN_DIST
        )
        time_elapsed = (now - self._last_move_t) > D405_MOVE_MIN_INTERVAL

        if moved_far_enough or time_elapsed:
            self.get_logger().info(f"D405 tracking -> x={x:.3f}  y={y:.3f}  z={z:.3f}")
            self._move_to_pose(x, y, z + Z_D405_TRACKING_HEIGHT)
            self._last_move_x = x
            self._last_move_y = y
            self._last_move_t = now

    def _esp32_callback(self, msg: Float32):
        """
        Always update history regardless of state — the grasp sequence reads
        this to apply live waist nudges between steps.
        """
        self._esp32_last_msg_t = time.time()
        self._esp32_history.append(msg.data)

    # ─────────────────────────────────────────────────────────────────────────
    # Worker loop (10 Hz)
    # ─────────────────────────────────────────────────────────────────────────

    def _worker_loop(self):
        while rclpy.ok():
            time.sleep(WORKER_PERIOD)

            with self._state_lock:
                state = self._state

            if   state == State.D405_TRACKING:
                self._watchdog_d405()
            elif state == State.ESP32_TRACKING:
                self._run_esp32_tracking()
            elif state == State.GRASPING:
                self._run_grasp_sequence()
            # DONE -> idle

    # ─────────────────────────────────────────────────────────────────────────
    # D405 watchdog
    # ─────────────────────────────────────────────────────────────────────────

    def _watchdog_d405(self):
        if (time.time() - self._esp32_last_msg_t) < ESP32_VISIBILITY_TIMEOUT:
            self.get_logger().info(
                "[watchdog] ESP32-CAM sees block - switching to ESP32 tracking"
            )
            with self._state_lock:
                self._state = State.ESP32_TRACKING

    # ─────────────────────────────────────────────────────────────────────────
    # ESP32 tracking — immediate grasp on first centred reading
    # ─────────────────────────────────────────────────────────────────────────

    def _run_esp32_tracking(self):
        if (time.time() - self._esp32_last_msg_t) >= ESP32_VISIBILITY_TIMEOUT:
            self.get_logger().warn("ESP32-CAM lost block - reverting to D405")
            with self._state_lock:
                self._state = State.D405_TRACKING
            return

        if len(self._esp32_history) < 2:
            return

        smoothed = sum(self._esp32_history) / len(self._esp32_history)

        # ── Centred → trigger grasp immediately, no counter ─────────────────
        if abs(smoothed) <= ESP32_CENTRED_THRESHOLD:
            self.get_logger().info("Block centred - beginning grasp sequence")
            with self._state_lock:
                self._state = State.GRASPING
            return

        # ── Not centred → nudge waist ───────────────────────────────────────
        dwaist    = WAIST_GAIN * smoothed
        new_waist = max(-WAIST_LIMIT, min(WAIST_LIMIT, self._waist_current + dwaist))

        if abs(new_waist - self._waist_current) < WAIST_MIN_DELTA:
            return

        self._waist_current = new_waist
        self.get_logger().info(
            f"Waist nudge -> {new_waist:+.4f} rad  "
            f"(offset={smoothed:+.3f}  delta={dwaist:+.4f})"
        )
        self._send_waist_joint(new_waist)

    # ─────────────────────────────────────────────────────────────────────────
    # Grasp sequence — live ESP32 waist nudges between each step
    # ─────────────────────────────────────────────────────────────────────────

    def _run_grasp_sequence(self):
        """
        Runs once in the worker thread.  State stays GRASPING throughout so
        no other handler fires.  _esp32_callback keeps updating _esp32_history
        in the background; _apply_grasp_waist_nudge() reads it before each
        move so the waist tracks the block even while the arm is descending.
        State is only flipped to DONE at the very end.
        """
        x = self._block_x
        y = self._block_y

        if x is None:
            self.get_logger().error("No block position stored - grasp aborted")
            with self._state_lock:
                self._state = State.DONE
            return

        # Seed waist from last known block position
        self._waist_current = max(
            -WAIST_LIMIT,
            min(WAIST_LIMIT, math.atan2(y, x))
        )

        # ── Step 1: open gripper ────────────────────────────────────────────
        self.get_logger().info("Step 1 - Open gripper")
        self._send_gripper("open")

        # ── Step 2: hover above block (nudge waist first) ───────────────────
        self.get_logger().info("Step 2 - Hover above block")
        self._apply_grasp_waist_nudge()
        self.moveit2.move_to_configuration(
            joint_positions=[self._waist_current,
                             ARM_SHOULDER_HOVER, ARM_ELBOW_HOVER,
                             ARM_WRIST_ANGLE,    ARM_WRIST_ROT],
            joint_names=self.moveit2.joint_names,
        )
        time.sleep(0.2)

        # ── Step 3: descend to grasp height (nudge waist again) ─────────────
        self.get_logger().info("Step 3 - Descend to grasp height")
        self._apply_grasp_waist_nudge()
        self.moveit2.move_to_configuration(
            joint_positions=[self._waist_current,
                             ARM_SHOULDER_GRASP, ARM_ELBOW_GRASP,
                             ARM_WRIST_ANGLE,    ARM_WRIST_ROT],
            joint_names=self.moveit2.joint_names,
        )
        time.sleep(0.2)

        # ── Step 4: close gripper ───────────────────────────────────────────
        self.get_logger().info("Step 4 - Close gripper")
        self._send_gripper("close")
        time.sleep(0.5)

        # ── Step 5: lift (block is in hand, no nudge needed) ────────────────
        self.get_logger().info("Step 5 - Lift block")
        self.moveit2.move_to_configuration(
            joint_positions=[self._waist_current,
                             ARM_SHOULDER_LIFT, ARM_ELBOW_LIFT,
                             ARM_WRIST_ANGLE,   ARM_WRIST_ROT],
            joint_names=self.moveit2.joint_names,
        )
        time.sleep(1.5)

        self.get_logger().info("Grasp sequence complete!")
        time.sleep(5.5)
        self._send_gripper("open")
        with self._state_lock:
            self._state = State.DONE

    # ─────────────────────────────────────────────────────────────────────────
    # Live waist nudge used during the grasp sequence
    # ─────────────────────────────────────────────────────────────────────────

    def _apply_grasp_waist_nudge(self):
        """
        Reads the latest smoothed ESP32 offset and folds it into
        _waist_current.  Called immediately before each move_to_configuration
        in the grasp sequence.  No motion command is issued here — the caller
        passes _waist_current to the joint config.
        """
        if len(self._esp32_history) < 2:
            return
        if (time.time() - self._esp32_last_msg_t) >= ESP32_VISIBILITY_TIMEOUT:
            self.get_logger().warn(
                "ESP32 not visible during grasp step - keeping current waist"
            )
            return

        smoothed  = sum(self._esp32_history) / len(self._esp32_history)
        dwaist    = WAIST_GAIN * smoothed
        new_waist = max(-WAIST_LIMIT, min(WAIST_LIMIT, self._waist_current + dwaist))

        self.get_logger().info(
            f"Grasp waist nudge -> {new_waist:+.4f} rad  "
            f"(offset={smoothed:+.3f}  delta={dwaist:+.4f})"
        )
        self._waist_current = new_waist

    # ─────────────────────────────────────────────────────────────────────────
    # Motion helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _move_to_pose(self, x: float, y: float, z: float):
        waist = math.atan2(y, x)
        waist = max(-WAIST_LIMIT, min(WAIST_LIMIT, waist))
        self._waist_current = waist

        try:
            self.moveit2.move_to_configuration(
                joint_positions=[waist, ARM_SHOULDER, ARM_ELBOW,
                                 ARM_WRIST_ANGLE, ARM_WRIST_ROT],
                joint_names=self.moveit2.joint_names,
            )
        except Exception as e:
            self.get_logger().error(f"move_to_pose error: {e}")

    def _send_waist_joint(self, waist_rad: float):
        try:
            self.moveit2.move_to_configuration(
                joint_positions=[waist_rad, ARM_SHOULDER, ARM_ELBOW,
                                 ARM_WRIST_ANGLE, ARM_WRIST_ROT],
                joint_names=self.moveit2.joint_names,
            )
        except Exception as e:
            self.get_logger().warn(f"move_to_configuration error: {e}")

    def _send_gripper(self, state: str):
        positions = GRIPPER_OPEN if state == "open" else GRIPPER_CLOSE
        try:
            self.moveit2_gripper.move_to_configuration(
                joint_positions=positions,
                joint_names=self.moveit2_gripper.joint_names,
            )
            self.get_logger().info(f"Gripper -> {state}")
        except Exception as e:
            self.get_logger().error(f"Gripper error: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = JengaCombinedNode()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()