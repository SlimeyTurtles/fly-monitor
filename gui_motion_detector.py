#!/usr/bin/env python3
import cv2
import numpy as np
import time
import csv
import datetime
from collections import defaultdict
import os
import argparse
import threading
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

class GUIMotionDetector:
    def __init__(self, stillness_threshold=300):
        self.stillness_threshold = stillness_threshold
        self.running = False
        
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
        
        # Initialize log files with date-based folder structure
        self.setup_log_files()
        
        # Setup GUI
        self.setup_gui()
    
    def setup_log_files(self):
        # Create date-based folder structure
        today = datetime.datetime.now().strftime('%Y-%m-%d')
        session_time = datetime.datetime.now().strftime('%H-%M-%S')
        
        self.log_folder = f"motion_logs/{today}"
        os.makedirs(self.log_folder, exist_ok=True)
        
        # Create session-specific files
        self.csv_file = f"{self.log_folder}/motion_log_{session_time}.csv"
        self.txt_file = f"{self.log_folder}/motion_log_{session_time}.txt"
        
        # Initialize CSV file with headers
        with open(self.csv_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Session_Start', 'Quadrant', 'Start_Time', 'End_Time', 'Duration_Seconds'])
        
        # Initialize text file
        with open(self.txt_file, 'w') as file:
            file.write(f"GUI Motion Detection Log - Session {session_time}\n")
            file.write("=" * 60 + "\n")
            file.write(f"Date: {today}\n")
            file.write(f"Stillness Threshold: {self.stillness_threshold} seconds\n")
            file.write(f"Approaching Threshold: 30 seconds\n")
            file.write("=" * 60 + "\n\n")
        
        print(f"Logs will be saved to: {self.log_folder}/")
        self.session_start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("Motion Detection - 24 Quadrants")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Video display
        self.video_label = ttk.Label(main_frame)
        self.video_label.grid(row=0, column=0, columnspan=2, pady=10)
        
        # Status frame
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="5")
        status_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # Status labels
        self.status_label = ttk.Label(status_frame, text="Initializing...")
        self.status_label.grid(row=0, column=0, sticky=tk.W)
        
        self.threshold_label = ttk.Label(status_frame, text=f"Threshold: {self.stillness_threshold}s")
        self.threshold_label.grid(row=1, column=0, sticky=tk.W)
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=2, column=0, columnspan=2, pady=10)
        
        self.start_button = ttk.Button(button_frame, text="Start", command=self.start_detection)
        self.start_button.grid(row=0, column=0, padx=5)
        
        self.stop_button = ttk.Button(button_frame, text="Stop", command=self.stop_detection, state="disabled")
        self.stop_button.grid(row=0, column=1, padx=5)
        
        self.save_button = ttk.Button(button_frame, text="Save Frame", command=self.save_frame)
        self.save_button.grid(row=0, column=2, padx=5)
        
        # Legend frame
        legend_frame = ttk.LabelFrame(main_frame, text="Legend", padding="5")
        legend_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(legend_frame, text="🟢 Green: Active motion", foreground="green").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(legend_frame, text="🟡 Orange: Approaching stillness (>30s)", foreground="orange").grid(row=1, column=0, sticky=tk.W)
        ttk.Label(legend_frame, text="🔴 Red: Stillness detected (>5min)", foreground="red").grid(row=2, column=0, sticky=tk.W)
        
        # Log display
        log_frame = ttk.LabelFrame(main_frame, text="Recent Events", padding="5")
        log_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        
        self.log_text = tk.Text(log_frame, height=6, width=60)
        log_scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scrollbar.set)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        log_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
    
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
            writer.writerow([self.session_start, quadrant_id, start_str, end_str, f"{duration:.1f}"])
        
        # Log to text file
        with open(self.txt_file, 'a') as file:
            file.write(f"Quadrant {quadrant_id:2d}: Still from {start_str} to {end_str} ({duration:.1f}s)\n")
        
        # Log to GUI
        log_message = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] STILLNESS: Quadrant {quadrant_id} ({duration:.1f}s)\n"
        self.log_text.insert(tk.END, log_message)
        self.log_text.see(tk.END)
        
        print(f"STILLNESS DETECTED - Quadrant {quadrant_id}: {duration:.1f}s")
    
    def draw_quadrants(self, frame):
        # Draw quadrant grid
        display_frame = frame.copy()
        current_time = time.time()
        
        for i in range(24):
            quad = self.quadrant_data[i]
            x, y, w, h = quad['x'], quad['y'], quad['width'], quad['height']
            
            # Calculate time since motion
            time_since_motion = current_time - quad['last_motion']
            
            # Choose color and status based on state
            if quad['is_still']:
                color = (0, 0, 255)  # Red for still
                status = "STILL"
                timer_text = f"{int(time_since_motion)}s"
            elif time_since_motion > 30:  # Approaching stillness at 30 seconds
                color = (0, 165, 255)  # Orange for approaching stillness
                status = "APPR"
                timer_text = f"{int(time_since_motion)}s"
            else:
                color = (0, 255, 0)  # Green for active
                status = "ACTV"
                timer_text = f"{int(time_since_motion)}s"
            
            # Draw rectangle
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            
            # Add quadrant number (top left)
            cv2.putText(display_frame, f"{i}", (x + 3, y + 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Add timer (center)
            timer_x = x + w // 2 - 15
            timer_y = y + h // 2
            cv2.putText(display_frame, timer_text, (timer_x, timer_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)
            
            # Add status (bottom)
            cv2.putText(display_frame, status, (x + 3, y + h - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        
        # Add timestamp
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(display_frame, timestamp, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return display_frame
    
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
                    log_message = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Stillness started in quadrant {quad_id}\n"
                    self.log_text.insert(tk.END, log_message)
                    self.log_text.see(tk.END)
        
        return frame
    
    def update_display(self):
        if not self.running:
            return
            
        try:
            frame = self.process_frame()
            display_frame = self.draw_quadrants(frame)
            
            # Convert to RGB for tkinter
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            
            # Resize for display
            display_height = 480
            display_width = int(display_height * self.width / self.height)
            rgb_frame = cv2.resize(rgb_frame, (display_width, display_height))
            
            # Convert to PhotoImage
            image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(image)
            
            # Update display
            self.video_label.configure(image=photo)
            self.video_label.image = photo
            
            # Update status
            still_count = sum(1 for quad in self.quadrant_data.values() if quad['is_still'])
            current_time = time.time()
            approaching_count = sum(1 for quad in self.quadrant_data.values() 
                                  if not quad['is_still'] and (current_time - quad['last_motion']) > 30)
            active_count = 24 - still_count - approaching_count
            
            status_text = f"Active: {active_count} | Approaching: {approaching_count} | Still: {still_count}"
            self.status_label.configure(text=status_text)
            
        except Exception as e:
            print(f"Error in update_display: {e}")
        
        # Schedule next update
        if self.running:
            self.root.after(100, self.update_display)  # Update every 100ms
    
    def start_detection(self):
        self.running = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        log_message = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Motion detection started\n"
        self.log_text.insert(tk.END, log_message)
        self.log_text.see(tk.END)
        self.update_display()
    
    def stop_detection(self):
        self.running = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        
        # Log any ongoing stillness periods
        current_time = time.time()
        for quad_id, quad in self.quadrant_data.items():
            if quad['is_still'] and not quad['stillness_logged']:
                self.log_stillness_event(quad_id, self.stillness_start_times[quad_id], current_time)
        
        log_message = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Motion detection stopped\n"
        self.log_text.insert(tk.END, log_message)
        self.log_text.see(tk.END)
    
    def save_frame(self):
        try:
            frame = self.capture_frame()
            display_frame = self.draw_quadrants(frame)
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'motion_frame_{timestamp}.jpg'
            cv2.imwrite(filename, display_frame)
            log_message = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Frame saved: {filename}\n"
            self.log_text.insert(tk.END, log_message)
            self.log_text.see(tk.END)
        except Exception as e:
            log_message = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Error saving frame: {e}\n"
            self.log_text.insert(tk.END, log_message)
            self.log_text.see(tk.END)
    
    def on_closing(self):
        if self.running:
            self.stop_detection()
        self.cap.release()
        self.root.destroy()
    
    def run(self):
        print("Starting GUI Motion Detection...")
        print(f"Resolution: {self.width}x{self.height} in 24 quadrants")
        print(f"Stillness threshold: {self.stillness_threshold} seconds")
        print("Use the GUI to start/stop detection")
        
        self.root.mainloop()

def main():
    parser = argparse.ArgumentParser(description='GUI Motion Detection Script')
    parser.add_argument('--threshold', type=int, default=300, 
                       help='Stillness threshold in seconds (default: 300 = 5 minutes)')
    
    args = parser.parse_args()
    
    try:
        detector = GUIMotionDetector(stillness_threshold=args.threshold)
        detector.run()
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())