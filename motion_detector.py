import cv2
import numpy as np
import time
import csv
import datetime
import sys
from collections import defaultdict
import threading
import os

try:
    from mss import mss
    MSS_AVAILABLE = True
except ImportError:
    MSS_AVAILABLE = False

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
except (ImportError, Exception):
    PYAUTOGUI_AVAILABLE = False

class QuadrantMotionDetector:
    def __init__(self, stillness_threshold=300, use_webcam=False):  # 5 minutes = 300 seconds
        self.stillness_threshold = stillness_threshold
        self.use_webcam = use_webcam
        
        # Initialize capture method
        if use_webcam:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("Error: Could not open webcam")
                sys.exit(1)
            # Get webcam resolution
            self.screen_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.screen_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"Using webcam with resolution: {self.screen_width}x{self.screen_height}")
        else:
            # Try different screen capture methods
            self.sct = None
            self.screen_width = 1920
            self.screen_height = 1080
            
            if MSS_AVAILABLE:
                try:
                    self.sct = mss()
                    self.monitor = self.sct.monitors[1]  # Primary monitor
                    self.screen_width = self.monitor['width']
                    self.screen_height = self.monitor['height']
                    print(f"Using MSS screen capture: {self.screen_width}x{self.screen_height}")
                except Exception as e:
                    print(f"MSS failed: {e}")
                    self.sct = None
            
            if self.sct is None and PYAUTOGUI_AVAILABLE:
                try:
                    # Test pyautogui
                    test_screenshot = pyautogui.screenshot()
                    self.screen_width, self.screen_height = test_screenshot.size
                    print(f"Using PyAutoGUI screen capture: {self.screen_width}x{self.screen_height}")
                except Exception as e:
                    print(f"PyAutoGUI failed: {e}")
                    print("Error: No working screen capture method found")
                    print("Try running with webcam mode: python motion_detector.py --webcam")
                    sys.exit(1)
        
        # Calculate quadrant dimensions (6x4 grid = 24 quadrants)
        self.quad_width = self.screen_width // 6
        self.quad_height = self.screen_height // 4
        
        # Motion tracking
        self.quadrant_data = {}
        self.previous_frames = {}
        self.motion_timestamps = defaultdict(list)
        self.stillness_start_times = {}
        self.recorded_events = []
        
        # Initialize quadrants
        for i in range(24):
            row = i // 6
            col = i % 6
            x = col * self.quad_width
            y = row * self.quad_height
            self.quadrant_data[i] = {
                'x': x, 'y': y,
                'width': self.quad_width,
                'height': self.quad_height,
                'last_motion': time.time(),
                'is_still': False,
                'stillness_logged': False
            }
        
        # Ensure output files exist
        self.csv_file = 'motion_log.csv'
        self.txt_file = 'motion_log.txt'
        self.init_log_files()
    
    def init_log_files(self):
        # Initialize CSV file with headers
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['Quadrant', 'Start_Time', 'End_Time', 'Duration_Seconds'])
        
        # Initialize text file
        if not os.path.exists(self.txt_file):
            with open(self.txt_file, 'w') as file:
                file.write("Motion Detection Log\n")
                file.write("=" * 50 + "\n\n")
    
    def capture_screen(self):
        if self.use_webcam:
            ret, frame = self.cap.read()
            if not ret:
                raise Exception("Failed to capture from webcam")
            return frame
        elif self.sct is not None:
            try:
                screenshot = self.sct.grab(self.monitor)
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                return frame
            except Exception as e:
                raise Exception(f"MSS capture failed: {e}")
        elif PYAUTOGUI_AVAILABLE:
            try:
                screenshot = pyautogui.screenshot()
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                return frame
            except Exception as e:
                raise Exception(f"PyAutoGUI capture failed: {e}")
        else:
            raise Exception("No capture method available")
    
    def detect_motion_in_quadrant(self, current_frame, quadrant_id):
        quad = self.quadrant_data[quadrant_id]
        x, y, w, h = quad['x'], quad['y'], quad['width'], quad['height']
        
        # Extract quadrant region
        current_quad = current_frame[y:y+h, x:x+w]
        current_gray = cv2.cvtColor(current_quad, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.GaussianBlur(current_gray, (21, 21), 0)
        
        # Check if we have a previous frame for this quadrant
        if quadrant_id not in self.previous_frames:
            self.previous_frames[quadrant_id] = current_gray
            return False
        
        # Calculate frame difference
        frame_diff = cv2.absdiff(self.previous_frames[quadrant_id], current_gray)
        thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Count non-zero pixels to determine motion
        motion_pixels = cv2.countNonZero(thresh)
        motion_threshold = (w * h) * 0.01  # 1% of quadrant area
        
        self.previous_frames[quadrant_id] = current_gray
        
        return motion_pixels > motion_threshold
    
    def log_stillness_event(self, quadrant_id, start_time, end_time):
        duration = end_time - start_time
        start_str = datetime.datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')
        end_str = datetime.datetime.fromtimestamp(end_time).strftime('%Y-%m-%d %H:%M:%S')
        
        # Log to CSV
        with open(self.csv_file, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([quadrant_id, start_str, end_str, f"{duration:.1f}"])
        
        # Log to text file
        with open(self.txt_file, 'a') as file:
            file.write(f"Quadrant {quadrant_id:2d}: Still from {start_str} to {end_str} ({duration:.1f}s)\n")
        
        print(f"Logged stillness in quadrant {quadrant_id}: {duration:.1f}s")
    
    def process_frame(self):
        frame = self.capture_screen()
        current_time = time.time()
        
        for quad_id in range(24):
            has_motion = self.detect_motion_in_quadrant(frame, quad_id)
            quad = self.quadrant_data[quad_id]
            
            if has_motion:
                # Motion detected - reset stillness tracking
                if quad['is_still'] and not quad['stillness_logged']:
                    # Log the stillness period that just ended
                    self.log_stillness_event(quad_id, self.stillness_start_times[quad_id], current_time)
                    quad['stillness_logged'] = True
                
                quad['last_motion'] = current_time
                quad['is_still'] = False
                quad['stillness_logged'] = False
                
            else:
                # No motion detected
                time_since_motion = current_time - quad['last_motion']
                
                if time_since_motion >= self.stillness_threshold and not quad['is_still']:
                    # Object has been still for required time
                    quad['is_still'] = True
                    self.stillness_start_times[quad_id] = quad['last_motion']
                    quad['stillness_logged'] = False
                    print(f"Stillness detected in quadrant {quad_id}")
    
    def draw_quadrants(self, frame):
        # Draw quadrant grid for visualization
        for i in range(24):
            quad = self.quadrant_data[i]
            x, y, w, h = quad['x'], quad['y'], quad['width'], quad['height']
            
            # Choose color based on state
            if quad['is_still']:
                color = (0, 0, 255)  # Red for still
            elif time.time() - quad['last_motion'] > 60:  # Getting close to stillness
                color = (0, 165, 255)  # Orange for approaching stillness
            else:
                color = (0, 255, 0)  # Green for active
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Add quadrant number
            cv2.putText(frame, str(i), (x + 10, y + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def run(self, show_preview=True):
        print("Starting motion detection...")
        print(f"Monitoring {self.screen_width}x{self.screen_height} screen in 24 quadrants")
        print(f"Stillness threshold: {self.stillness_threshold} seconds")
        print("Press 'q' to quit")
        
        try:
            while True:
                self.process_frame()
                
                if show_preview:
                    # Create a smaller preview frame
                    preview_frame = self.capture_screen()
                    preview_frame = cv2.resize(preview_frame, (800, 600))
                    
                    # Scale quadrant coordinates for preview
                    scale_x = 800 / self.screen_width
                    scale_y = 600 / self.screen_height
                    
                    # Draw scaled quadrants
                    for i in range(24):
                        quad = self.quadrant_data[i]
                        x = int(quad['x'] * scale_x)
                        y = int(quad['y'] * scale_y)
                        w = int(quad['width'] * scale_x)
                        h = int(quad['height'] * scale_y)
                        
                        if quad['is_still']:
                            color = (0, 0, 255)
                        elif time.time() - quad['last_motion'] > 60:
                            color = (0, 165, 255)
                        else:
                            color = (0, 255, 0)
                        
                        cv2.rectangle(preview_frame, (x, y), (x + w, y + h), color, 1)
                        cv2.putText(preview_frame, str(i), (x + 5, y + 15), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    
                    cv2.imshow('Motion Detection Preview', preview_frame)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                time.sleep(0.5)  # Check every 0.5 seconds
                
        except KeyboardInterrupt:
            print("\nStopping motion detection...")
        
        finally:
            # Log any ongoing stillness periods
            current_time = time.time()
            for quad_id, quad in self.quadrant_data.items():
                if quad['is_still'] and not quad['stillness_logged']:
                    self.log_stillness_event(quad_id, self.stillness_start_times[quad_id], current_time)
            
            if self.use_webcam:
                self.cap.release()
            cv2.destroyAllWindows()
            print("Motion detection stopped. Check motion_log.csv and motion_log.txt for results.")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Motion Detection Script')
    parser.add_argument('--webcam', action='store_true', help='Use webcam instead of screen capture')
    parser.add_argument('--threshold', type=int, default=300, help='Stillness threshold in seconds (default: 300)')
    parser.add_argument('--no-preview', action='store_true', help='Disable preview window')
    
    args = parser.parse_args()
    
    try:
        detector = QuadrantMotionDetector(stillness_threshold=args.threshold, use_webcam=args.webcam)
        detector.run(show_preview=not args.no_preview)
    except Exception as e:
        print(f"Error: {e}")
        if not args.webcam:
            print("\nTry using webcam mode:")
            print("python motion_detector.py --webcam")
        sys.exit(1)