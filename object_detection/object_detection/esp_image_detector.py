#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge
import cv2
import numpy as np
from collections import deque


class SimpleJengaDetector(Node):
    def __init__(self):
        super().__init__('simple_jenga_detector')
        self.bridge = CvBridge()

        self.jenga_pub = self.create_publisher(Float32, '/esp32/detected_jenga_offset_x', 10)

        # Camera constants
        self.WIDTH      = 640
        self.HEIGHT     = 480
        self.CENTER_X   = self.WIDTH // 2
        self.DEAD_LEFT  = 300
        self.DEAD_RIGHT = 340

        # Stability
        self._offset_history = deque(maxlen=4)
        self._last_published = None

        # ── Tunable HSV bounds (tweak these during testing) ───────────────
        self.WOOD_LOW_1  = np.array([8,  40,  180])   # tight around actual readings
        self.WOOD_HIGH_1 = np.array([20, 120, 255])   # V ceiling raised to 255

        self.WOOD_LOW_2  = np.array([0, 0, 0])
        self.WOOD_HIGH_2 = np.array([0, 0, 0])

        self.BG_LOW  = np.array([0,   0,   200])
        self.BG_HIGH = np.array([180, 35,  255])

        # ── Tunable contour filters ───────────────────────────────────────
        self.AREA_MIN   = 1500
        self.AREA_MAX   = 40000
        self.RECT_FILL  = 0.28

        # ── Debug: show HSV value at mouse click ──────────────────────────
        self._hsv_frame  = None
        self._click_info = ""
        cv2.namedWindow('3. Detections')
        cv2.setMouseCallback('3. Detections', self._on_mouse)

        self.image_sub = self.create_subscription(
            Image, '/camera/image', self.image_callback, 10
        )
        self.get_logger().info('Jenga Detector (tuning mode) started.')
        self.get_logger().info('Click anywhere on the Detections window to read HSV values.')

    # ── Mouse click → print HSV at that pixel ─────────────────────────────
    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self._hsv_frame is not None:
            h_val, s_val, v_val = self._hsv_frame[y, x]
            self._click_info = f"HSV @ ({x},{y}): H={h_val} S={s_val} V={v_val}"
            self.get_logger().info(self._click_info)

    # ── Mask builder ──────────────────────────────────────────────────────
    def _build_mask(self, hsv):
        wood1 = cv2.inRange(hsv, self.WOOD_LOW_1, self.WOOD_HIGH_1)
        wood2 = cv2.inRange(hsv, self.WOOD_LOW_2, self.WOOD_HIGH_2)
        bg    = cv2.inRange(hsv, self.BG_LOW,    self.BG_HIGH)

        mask = cv2.bitwise_and(cv2.bitwise_or(wood1, wood2), cv2.bitwise_not(bg))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return mask

    # ── Contour scorer ────────────────────────────────────────────────────
    def _score_contour(self, contour):
        area = cv2.contourArea(contour)
        if area < self.AREA_MIN or area > self.AREA_MAX:
            return None

        x, y, bw, bh = cv2.boundingRect(contour)
        aspect = bw / max(bh, 1)

        horizontal = 1.4 < aspect < 6.5
        vertical   = 0.13 < aspect < 0.72
        if not (horizontal or vertical):
            return None

        rect_fill = area / max(bw * bh, 1)
        if rect_fill < self.RECT_FILL:
            return None

        ideal   = 3.0 if aspect >= 1.0 else 1 / 3.0
        penalty = abs(aspect - ideal) / ideal
        score   = area * rect_fill * (1.0 - min(penalty, 0.9))
        return score, (x, y, bw, bh), area

    # ── Offset helpers ────────────────────────────────────────────────────
    def _compute_offset(self, cx: int) -> float:
        """
        Returns a proportional offset in [-1.0, +1.0] based on how far
        the block centre is from the frame centre (320).

        Dead zone 280–360 → offset = 0.0  (no correction needed)
        Block at left edge (0)   → offset = +1.0
        Block at right edge (640) → offset = -1.0

        The sign convention matches the waist node:
        positive offset → waist rotates to bring block rightward into centre
        negative offset → waist rotates to bring block leftward into centre
        """
        # Already centred — do nothing
        if self.DEAD_LEFT <= cx <= self.DEAD_RIGHT:
            return 0.0

        # Distance from frame centre, normalised by the half-width
        # so the full left/right edge maps to exactly ±1.0
        error = self.CENTER_X - cx          # positive = block is left of centre
        offset = error / self.CENTER_X      # normalise: CENTER_X px → ±1.0
        value = float(np.clip(offset, -1.0, 1.0))
        self.get_logger().info(f'offset :{value} ')
        return value

    def _stable_offset(self, offset):
        self._offset_history.append(offset)
        if len(self._offset_history) < 2:
            return None
        return float(np.mean(self._offset_history))

    # ── Main callback ──────────────────────────────────────────────────────
    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            vis   = frame.copy()
            h, w  = frame.shape[:2]

            blurred          = cv2.GaussianBlur(frame, (5, 5), 0)
            hsv              = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
            self._hsv_frame  = hsv                    # for mouse click readout

            mask = self._build_mask(hsv)

            # ── Show individual mask bands for easier tuning ──────────────
            wood1_mask = cv2.inRange(hsv, self.WOOD_LOW_1,  self.WOOD_HIGH_1)
            wood2_mask = cv2.inRange(hsv, self.WOOD_LOW_2,  self.WOOD_HIGH_2)
            # cv2.imshow('4. Band 1 (primary wood)',  wood1_mask)
            # cv2.imshow('5. Band 2 (pale wood)',     wood2_mask)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # ── Draw ALL candidates in grey so you can see what's rejected ─
            for c in contours:
                area = cv2.contourArea(c)
                if self.AREA_MIN < area < self.AREA_MAX:
                    x, y, bw, bh = cv2.boundingRect(c)
                    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (60, 60, 60), 1)
                    cv2.putText(vis, f"a={area:.0f}",
                                (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1)

            best_score = -1.0
            best_bbox  = None
            best_area  = None
            for c in contours:
                result = self._score_contour(c)
                if result is None:
                    continue
                score, bbox, area = result
                if score > best_score:
                    best_score = score
                    best_bbox  = bbox
                    best_area  = area

            offset_x  = 0.0
            side_text  = "No Jenga"

            if best_bbox is not None:
                x, y, bw, bh = best_bbox
                cx = x + bw // 2

                raw_offset = self._compute_offset(cx)
                stable     = self._stable_offset(raw_offset)

                if stable is not None:
                    offset_x = stable

                    color = (0, 0, 255) if cx < self.DEAD_LEFT else \
                            (0, 255, 0) if cx > self.DEAD_RIGHT else \
                            (255, 255, 0)
                    side_text = (
                        f"LEFT  cx={cx}" if cx < self.DEAD_LEFT else
                        f"RIGHT cx={cx}" if cx > self.DEAD_RIGHT else
                        f"CENTERED cx={cx}"
                    )

                    if (self._last_published is None or
                            abs(offset_x - self._last_published) > 0.01):
                        pub = Float32()
                        pub.data = offset_x
                        self.jenga_pub.publish(pub)
                        self._last_published = offset_x

                    cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 3)
                    cv2.line(vis, (cx, y), (cx, y + bh), color, 2)
                    cv2.putText(vis, f"{side_text}  off={offset_x:+.3f}",
                                (x, max(y - 10, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                    cv2.putText(vis, f"area={best_area:.0f}  score={best_score:.0f}",
                                (x, y + bh + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                else:
                    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (128, 128, 128), 2)
                    side_text = "UNSTABLE"
            else:
                self._offset_history.clear()
                if self._last_published != 0.0:
                    pub = Float32()
                    pub.data = 0.0
                    self.jenga_pub.publish(pub)
                    self._last_published = 0.0

            # ── Overlay ───────────────────────────────────────────────────
            cv2.line(vis, (self.DEAD_LEFT,  0), (self.DEAD_LEFT,  h), (0, 255, 255), 1)
            cv2.line(vis, (self.CENTER_X,   0), (self.CENTER_X,   h), (255,   0,  0), 2)
            cv2.line(vis, (self.DEAD_RIGHT, 0), (self.DEAD_RIGHT, h), (0, 255, 255), 1)
            cv2.putText(vis, f"dead {self.DEAD_LEFT}-{self.DEAD_RIGHT} | {side_text}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # Print clicked HSV value on screen so you don't have to watch terminal
            if self._click_info:
                cv2.putText(vis, self._click_info,
                            (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # cv2.imshow('1. Original',   frame)
            cv2.imshow('2. Wood Mask',  mask)
            cv2.imshow('3. Detections', vis)
            cv2.waitKey(1)

        except Exception as e:
            self.get_logger().error(f'Detection error: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = SimpleJengaDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == '__main__':
    main()