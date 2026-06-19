#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseArray, Pose
from cv_bridge import CvBridge
import cv2
import numpy as np
import pyrealsense2 as rs2
import threading

class JengaDetectorNode(Node):
    def __init__(self):
        super().__init__('jenga_detector_node')
        self.bridge = CvBridge()
        
        # Original color subscription
        self.image_sub = self.create_subscription(
            Image,
            '/camera/camera/color/image_rect_raw',
            self.image_callback,
            10
        )
        
        
        self.depth_sub = self.create_subscription(
            Image, 
            '/camera/camera/aligned_depth_to_color/image_raw', 
            self.depth_callback, 
            10
        )
        self.camera_info_sub = self.create_subscription(
            CameraInfo, 
            '/camera/camera/color/camera_info', 
            self.camera_info_callback, 
            10
        )
        
        # Publishers
        self.detection_image_pub = self.create_publisher(Image, '/jenga/detections', 10)
        self.jenga_poses_pub = self.create_publisher(PoseArray, '/jenga/poses_3d', 10)
        
        # Storage for depth data
        self.depth_image = None
        self.intrinsics = None
        self.depth_scale = 0.001  # D405 specific
        self.depth_lock = threading.Lock()
        
        self.get_logger().info('Jenga Block Detector started with 3D support!')

    

    def camera_info_callback(self, msg):
        """Convert ROS CameraInfo to pyrealsense2 intrinsics - FIXED"""
        try:
            self.intrinsics = rs2.intrinsics()
            self.intrinsics.width = msg.width
            self.intrinsics.height = msg.height
            
            # ✅ CORRECT: msg.k[2] NOT msg.K[2]
            self.intrinsics.ppx = msg.k[2]      # Principal point X
            self.intrinsics.ppy = msg.k[5]      # Principal point Y  
            self.intrinsics.fx = msg.k[0]       # Focal length X
            self.intrinsics.fy = msg.k[4]       # Focal length Y
            
            self.intrinsics.model = rs2.distortion.inverse_brown_conrady
            self.intrinsics.coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
            
            #print(f"✅ INTRINSICS LOADED: fx={self.intrinsics.fx:.1f}, fy={self.intrinsics.fy:.1f}")
            #print(f"   Principal: ({self.intrinsics.ppx:.1f}, {self.intrinsics.ppy:.1f})")
            
        except Exception as e:
            print(f"❌ INTRINSICS ERROR: {e}")
            import traceback
            traceback.print_exc()

    def depth_callback(self, msg):
        """Store latest aligned depth image"""
        try:
            with self.depth_lock:
                self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'Depth callback error: {e}')

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            frame_copy = frame.copy()
            h, w = frame.shape[:2]
            
            # === STEP 1-4: YOUR EXISTING DETECTION CODE (unchanged) ===
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_bg = np.array([0, 0, 200])
            upper_bg = np.array([180, 30, 255])
            bg_mask = cv2.inRange(hsv, lower_bg, upper_bg)
            
            lower_wood = np.array([5, 50, 50])
            upper_wood = np.array([25, 255, 200])
            wood_mask = cv2.inRange(hsv, lower_wood, upper_wood)
            
            object_mask = cv2.bitwise_and(wood_mask, cv2.bitwise_not(bg_mask))
            kernel = np.ones((3,3), np.uint8)
            object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, kernel)
            object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            jenga_blocks_2d = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 2000 or area > 30000:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                if (1.5 < aspect_ratio < 6.0) or (0.15 < aspect_ratio < 0.7):
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect)
                    box = np.int0(box)
                    contour_area = cv2.contourArea(contour)
                    rect_area = cv2.contourArea(box)
                    
                    if rect_area > 0 and contour_area / rect_area > 0.7:
                        jenga_blocks_2d.append((x, y, w, h, area))
            
            # === PRINT ALL 3D POSITIONS TO CONSOLE ===
            jenga_blocks_2d.sort(key=lambda x: x[4], reverse=True)
            
            depth_data = None
            with self.depth_lock:
                if self.depth_image is not None:
                    depth_data = self.depth_image.copy()
            if depth_data is not None:
                # print(f"🔍 DEPTH DEBUG: shape={depth_data.shape}, min={np.min(depth_data):.3f}, max={np.max(depth_data):.3f}")
                # print(f"🔍 Sample pixels: center={depth_data[240,320]:.3f}, block1={depth_data[212,302]:.3f}")
                valid_count = np.sum(depth_data > 0.08)
                # print(f"🔍 Valid pixels: {valid_count}/{depth_data.size} ({valid_count/depth_data.size*100:.1f}%)")

            
           # print("\n" + "="*80)
            #print("🧱 JENGA BLOCK 3D POSITIONS (Camera Frame, Meters)")
            #print("="*80)

           
            jenga_blocks_3d = []

            for i, (x, y, w, h, area) in enumerate(jenga_blocks_2d):
                pixel_x = x + w // 2
                pixel_y = y + h // 2
                
                # Draw 2D detection
                cv2.rectangle(frame_copy, (x, y), (x+w, y+h), (0, 255, 0), 3)
                cv2.line(frame_copy, (x+w//2, y), (x+w//2, y+h), (0, 255, 0), 2)
                
                xyz_text = ""
                if depth_data is not None and self.intrinsics is not None:
                    depth_raw = int(depth_data[pixel_y, pixel_x])
                    
                    if depth_raw == 0 or depth_raw < 65:
                        # print(f"⚠️  BLOCK #{i+1:2d} | INVALID ({depth_raw})")
                        continue
                    else:
                        depth_m = float(depth_raw) * self.depth_scale
                        
                        if 0.07 < depth_m < 3.0:
                            # ✅ EXACT WORKING SYNTAX FROM EXAMPLES
                            pixel_coord = [float(pixel_x), float(pixel_y)]
                            point_3d = rs2.rs2_deproject_pixel_to_point(self.intrinsics, pixel_coord, depth_m)
                            
                            jenga_blocks_3d.append({
                                'pixel': (pixel_x, pixel_y),
                                'bbox': (x, y, w, h),
                                'pose': point_3d,
                                'area': area
                            })
                            
                            # print(f"🧱 BLOCK #{i+1:2d} | "
                            #     f"XYZ: ({point_3d[0]:6.3f}, {point_3d[1]:6.3f}, {point_3d[2]:6.3f})m")
                            
                            xyz_text = f" X:{point_3d[0]:.2f}Y:{point_3d[1]:.2f}Z:{point_3d[2]:.2f}"
                        # else:
                            # print(f"⚠️  BLOCK #{i+1:2d} | OUT OF RANGE {depth_m:.3f}m")
                # else:
                    # print(f"⏳ BLOCK #{i+1:2d} | NO DATA")


            
            # Summary line
            #if jenga_blocks_3d:
            #    print(f"✅ Found {len(jenga_blocks_3d)} valid 3D blocks. "
             #       f"LARGEST: {jenga_blocks_3d[0]['pose']}")
            # else:
            #     print("❌ No valid 3D blocks detected")
            # print("="*80 + "\n")
            
            # Labels (existing)
            for i, block in enumerate(jenga_blocks_2d):
                x, y, w, h, area = block
                confidence = min(100, int(100 * area / 15000))
                label = f'Jenga #{i+1} ({confidence}%){xyz_text}'
                cv2.putText(frame_copy, label, (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # === PUBLISH ===
            detection_img_msg = self.bridge.cv2_to_imgmsg(frame_copy, encoding='bgr8')
            detection_img_msg.header = msg.header
            self.detection_image_pub.publish(detection_img_msg)
            
            if jenga_blocks_3d:
                self.publish_3d_poses(jenga_blocks_3d, msg.header)
            
            # Debug windows
            SHOW_WINDOWS = True
            if SHOW_WINDOWS:
                cv2.imshow('Original', frame)
                cv2.imshow('Object Mask', object_mask)
                cv2.imshow('Jenga Detections 3D', frame_copy)
                cv2.waitKey(1)
                         
        except Exception as e:
            self.get_logger().error(f'Error: {str(e)}')

    def publish_3d_poses(self, blocks_3d, header):
        """Publish 3D block positions as PoseArray for robot arm"""
        pose_array = PoseArray()
        pose_array.header = header
        pose_array.header.frame_id = "camera_color_optical_frame"  # RealSense frame
        pose_array.header.stamp = self.get_clock().now().to_msg()
        
        for block in blocks_3d:
            pose = Pose()
            xyz = block['pose']
            pose.position.x = float(xyz[0])
            pose.position.y = float(xyz[1])
            pose.position.z = float(xyz[2])
            pose_array.poses.append(pose)
        
        self.jenga_poses_pub.publish(pose_array)
        # self.get_logger().info(f'Published {len(blocks_3d)} Jenga block 3D poses')

def main(args=None):
    rclpy.init(args=args)
    node = JengaDetectorNode()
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
