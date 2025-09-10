#!/usr/bin/env python3
import cv2
import numpy as np
import time
import csv
import datetime
from collections import defaultdict
import os
import argparse

class WebcamQuadrantDetector:
    def __init__(self, stillness_threshold=300):
        self.stillness_threshold = stillness_threshold
        
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise Exception("Could not open webcam")
        
        # Get webcam resolution
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Calculate quadrant dimensions (6x4 grid = 24 quadrants)
        self.quad_width = self.width // 6
        self.quad_height = self.height // 4
        
        print(f"Webcam resolution: {self.width}x{self.height}")
        print(f"Quadrant size: {self.quad_width}x{self.quad_height}")
        
        # Motion tracking
        self.quadrant_data = {}
        self.previous_frames = {}
        self.stillness_start_times = {}
        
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
        
        # Initialize log files
        self.csv_file = 'webcam_motion_log.csv'
        self.txt_file = 'webcam_motion_log.txt'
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
                file.write("Webcam Motion Detection Log\n")
                file.write("=" * 50 + "\n\n")
    
    def capture_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            raise Exception("Failed to capture from webcam")
        return frame
    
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
        
        print(f"STILLNESS DETECTED - Quadrant {quadrant_id}: {duration:.1f}s")
    
    def draw_quadrants(self, frame):
        # Draw quadrant grid
        for i in range(24):
            quad = self.quadrant_data[i]
            x, y, w, h = quad['x'], quad['y'], quad['width'], quad['height']
            
            # Choose color based on state
            current_time = time.time()
            time_since_motion = current_time - quad['last_motion']
            
            if quad['is_still']:
                color = (0, 0, 255)  # Red for still
                status = "STILL"
            elif time_since_motion > 60:  # Getting close to stillness
                color = (0, 165, 255)  # Orange for approaching stillness
                status = f"{int(time_since_motion)}s"
            else:
                color = (0, 255, 0)  # Green for active
                status = "ACTIVE"
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Add quadrant number and status
            cv2.putText(frame, f"{i}", (x + 5, y + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.putText(frame, status, (x + 5, y + h - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        
        return frame
    
    def process_frame(self):
        frame = self.capture_frame()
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
                    print(f"Stillness started in quadrant {quad_id}")
        
        return frame
    
    def run(self, show_preview=True):
        print("Starting webcam motion detection...")
        print(f"Resolution: {self.width}x{self.height} in 24 quadrants")
        print(f"Stillness threshold: {self.stillness_threshold} seconds")
        print("Press 'q' to quit, 's' to save current frame")
        
        try:
            while True:
                frame = self.process_frame()
                
                if show_preview:
                    display_frame = self.draw_quadrants(frame.copy())
                    
                    # Add info overlay
                    info_text = f"Monitoring 24 quadrants | Threshold: {self.stillness_threshold}s"
                    cv2.putText(display_frame, info_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    cv2.imshow('Webcam Motion Detection', display_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        # Save current frame
                        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                        filename = f'motion_frame_{timestamp}.jpg'
                        cv2.imwrite(filename, display_frame)
                        print(f"Frame saved as {filename}")
                
                time.sleep(0.1)  # Check every 100ms
                
        except KeyboardInterrupt:
            print("\nStopping motion detection...")
        
        finally:
            # Log any ongoing stillness periods
            current_time = time.time()
            for quad_id, quad in self.quadrant_data.items():
                if quad['is_still'] and not quad['stillness_logged']:
                    self.log_stillness_event(quad_id, self.stillness_start_times[quad_id], current_time)
            
            self.cap.release()
            cv2.destroyAllWindows()
            print(f"Motion detection stopped. Check {self.csv_file} and {self.txt_file} for results.")

def main():
    parser = argparse.ArgumentParser(description='Webcam Motion Detection Script')
    parser.add_argument('--threshold', type=int, default=300, 
                       help='Stillness threshold in seconds (default: 300)')
    parser.add_argument('--no-preview', action='store_true', 
                       help='Disable preview window')
    
    args = parser.parse_args()
    
    try:
        detector = WebcamQuadrantDetector(stillness_threshold=args.threshold)
        detector.run(show_preview=not args.no_preview)
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())