import cv2 as cv
import numpy as np
from Table import BallType

class BallCorrector:
    def __init__(self, img, balls_with_types):
        """
        balls_with_types: list of (x, y, r, ball_type)
        """
        self.img = img.copy()
        self.balls = list(balls_with_types)  # make mutable copy
        self.display = None
        self.selected_ball = None
        
        # Define the cycle order for ball types
        self.type_cycle = [BallType.SOLID, BallType.STRIPE, BallType.CUE, BallType.EIGHT]
        
        # Colors for visualization (BGR)
        self.type_colors = {
            BallType.SOLID: (0, 255, 0),      # Green
            BallType.STRIPE: (255, 165, 0),   # Orange
            BallType.CUE: (255, 255, 255),    # White
            BallType.EIGHT: (0, 0, 0),        # Black
        }
        
    def get_ball_at_point(self, x, y):
        """Find which ball was clicked (if any)"""
        for i, (bx, by, br, btype) in enumerate(self.balls):
            dist = np.sqrt((x - bx)**2 + (y - by)**2)
            if dist <= br * 1.2:  # 20% tolerance for easier clicking
                return i
        return None
    
    def cycle_ball_type(self, ball_idx):
        """Cycle to next ball type"""
        bx, by, br, current_type = self.balls[ball_idx]
        current_idx = self.type_cycle.index(current_type)
        next_idx = (current_idx + 1) % len(self.type_cycle)
        new_type = self.type_cycle[next_idx]
        self.balls[ball_idx] = (bx, by, br, new_type)
        
    def delete_ball(self, ball_idx):
        """Remove a ball from the list"""
        del self.balls[ball_idx]
        if self.selected_ball == ball_idx:
            self.selected_ball = None
        elif self.selected_ball is not None and self.selected_ball > ball_idx:
            self.selected_ball -= 1
    
    def draw_overlay(self):
        """Draw all balls with their current classifications"""
        self.display = self.img.copy()
        
        for i, (x, y, r, btype) in enumerate(self.balls):
            color = self.type_colors[btype]
            x, y, r = int(x), int(y), int(r)
            
            # Draw circle with type-specific color
            thickness = 4 if i == self.selected_ball else 2
            cv.circle(self.display, (x, y), r, color, thickness)
            
            # Draw small center dot
            cv.circle(self.display, (x, y), 3, (0, 0, 255), -1)
            
            # Draw type label with background
            label = btype.name
            font = cv.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2
            
            (text_w, text_h), baseline = cv.getTextSize(label, font, font_scale, font_thickness)
            
            # Position label above ball
            label_x = x - text_w // 2
            label_y = y - r - 15
            
            # Draw background rectangle
            if btype == BallType.EIGHT:
                bg_color = (255, 255, 255)
                text_color = (0, 0, 0)
            else:
                bg_color = color
                text_color = (255, 255, 255) if btype != BallType.CUE else (0, 0, 0)
            
            cv.rectangle(self.display, 
                        (label_x - 5, label_y - text_h - 5),
                        (label_x + text_w + 5, label_y + baseline + 5),
                        bg_color, -1)
            
            cv.putText(self.display, label, (label_x, label_y),
                      font, font_scale, text_color, font_thickness)
        
        # Draw instructions
        instructions = [
            "Left Click: Cycle ball type",
            "Right Click: Delete ball",
            "Press 'q' or ESC: Done"
        ]
        
        y_offset = 30
        for instruction in instructions:
            cv.putText(self.display, instruction, (10, y_offset),
                      cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv.putText(self.display, instruction, (10, y_offset),
                      cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            y_offset += 25
        
        return self.display
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks"""
        if event == cv.EVENT_LBUTTONDOWN:
            # Left click: cycle ball type
            ball_idx = self.get_ball_at_point(x, y)
            if ball_idx is not None:
                self.cycle_ball_type(ball_idx)
                self.selected_ball = ball_idx
                self.draw_overlay()
                cv.imshow("Ball Correction", self.display)
        
        elif event == cv.EVENT_RBUTTONDOWN:
            # Right click: delete ball
            ball_idx = self.get_ball_at_point(x, y)
            if ball_idx is not None:
                self.delete_ball(ball_idx)
                self.draw_overlay()
                cv.imshow("Ball Correction", self.display)
    
    def run(self):
        """Run the interactive correction UI"""
        window_name = "Ball Correction"
        cv.namedWindow(window_name)
        cv.setMouseCallback(window_name, self.mouse_callback)
        
        self.draw_overlay()
        cv.imshow(window_name, self.display)
        
        while True:
            key = cv.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # 'q' or ESC
                break
        
        cv.destroyWindow(window_name)
        return self.balls
