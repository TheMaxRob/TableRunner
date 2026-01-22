import cv2
import numpy as np
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt

class PoolBallDetector:
    """
    Pipeline for detecting and classifying pool balls from overhead images.
    Steps: Binary masking -> Connected components -> Patch extraction -> YOLO classification
    """
    
    def __init__(self, 
                 min_area: int = 5000,
                 max_area: int = 50000,
                 patch_padding: float = 1.2):
        """
        Args:
            min_area: Minimum ball area in pixels (filters out noise)
            max_area: Maximum ball area in pixels (filters out large artifacts)
            patch_padding: Multiplier for patch size (1.2 = 20% padding around ball)
        """
        self.min_area = min_area
        self.max_area = max_area
        self.patch_padding = patch_padding


    def create_binary_mask(self, image: np.ndarray, visualize: bool = False, felt_color: str = 'gray') -> np.ndarray:
        # image is already cropped to table ROI
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if felt_color == 'gray':
            saturation = hsv[:, :, 1]
            value = hsv[:, :, 2]
            
            # Colored balls (easy)
            _, colored_mask = cv2.threshold(saturation, 30, 255, cv2.THRESH_BINARY)
            _, value_mask = cv2.threshold(value, 40, 255, cv2.THRESH_BINARY)
            colored_mask = cv2.bitwise_and(colored_mask, value_mask)
            
            # For 8-ball: be VERY strict
            # Must be: very dark + very low saturation + reasonable size + circular
            _, very_dark = cv2.threshold(value, 40, 255, cv2.THRESH_BINARY_INV)
            _, very_low_sat = cv2.threshold(saturation, 20, 255, cv2.THRESH_BINARY_INV)
            
            # 8-ball candidates: dark AND unsaturated
            eight_ball_candidates = cv2.bitwise_and(very_dark, very_low_sat)
            
            # Clean up with morphology
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
            eight_ball_candidates = cv2.morphologyEx(eight_ball_candidates, cv2.MORPH_OPEN, kernel)
            
            # Filter by size and shape
            contours, _ = cv2.findContours(eight_ball_candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            eight_ball_mask = np.zeros_like(eight_ball_candidates)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Must be reasonable size (not tiny shadow bits)
                if area < 2000 or area > 50000:
                    continue
                
                # Check if it's round
                perimeter = cv2.arcLength(contour, True)
                if perimeter == 0:
                    continue
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                
                # Must be reasonably circular
                if circularity > 0.5:
                    cv2.drawContours(eight_ball_mask, [contour], -1, 255, -1)
            
            # Combine all ball masks
            ball_mask = cv2.bitwise_or(colored_mask, eight_ball_mask)
        else:
            saturation = hsv[:, :, 1]
            value = hsv[:, :, 2]

            lower_blue_felt = np.array([90, 40, 60])
            upper_blue_felt = np.array([130, 255, 255])
            felt_mask = cv2.inRange(hsv, lower_blue_felt, upper_blue_felt)

            ball_mask = cv2.bitwise_not(felt_mask)

            # add white ball
            _, white_mask = cv2.threshold(value, 180, 255, cv2.THRESH_BINARY)
            _, low_sat_mask = cv2.threshold(saturation, 50, 255, cv2.THRESH_BINARY_INV)
            white_ball_mask = cv2.bitwise_and(white_mask, low_sat_mask)

            # add 8 ball
            _, eight_ball_mask = cv2.threshold(value, 50, 255, cv2.THRESH_BINARY_INV)
            _, very_low_sat = cv2.threshold(saturation, 30, 255, cv2.THRESH_BINARY_INV)
            eight_ball_mask = cv2.bitwise_and(eight_ball_mask, very_low_sat)

            ball_mask = cv2.bitwise_or(ball_mask, white_ball_mask)
            ball_mask = cv2.bitwise_or(ball_mask, eight_ball_mask)

        # morph cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN, kernel)

        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, kernel_large)

        # fill contours
        contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            cv2.drawContours(ball_mask, [c], 0, 255, -1)

        if visualize:
            plt.figure(figsize=(12,4))
            plt.subplot(1,3,1); plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); plt.axis("off"); plt.title("Original")
            #plt.subplot(1,3,2); plt.imshow(felt_mask, cmap="gray"); plt.axis("off"); plt.title("Felt")
            plt.subplot(1,3,3); plt.imshow(ball_mask, cmap="gray"); plt.axis("off"); plt.title("Ball mask")
            plt.show()

        return ball_mask

    def detect_balls_by_islands(self, image: np.ndarray, mask: np.ndarray, visualize: bool = True):
        # image and mask are both ROI coords
        mask = mask.astype(np.uint8)
        height, width = mask.shape
        visited = np.zeros((height, width), dtype=bool)
        islands = []

        def bfs(sy, sx):
            queue = [(sy, sx)]
            visited[sy, sx] = True
            pixels = [(sy, sx)]
            directions = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
            while queue:
                y, x = queue.pop(0)
                for dy, dx in directions:
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < height and 0 <= nx < width and not visited[ny,nx] and mask[ny,nx] == 255:
                        visited[ny,nx] = True
                        queue.append((ny,nx))
                        pixels.append((ny,nx))
            return pixels

        for py in range(height):
            for px in range(width):
                if mask[py, px] == 255 and not visited[py, px]:
                    islands.append(bfs(py, px))

        bboxes = []
        for island in islands:
            n = len(island)
            if n > 25000:
                ys = [p[0] for p in island]
                xs = [p[1] for p in island]
                min_y, max_y = min(ys), max(ys)
                min_x, max_x = min(xs), max(xs)

                cy = (min_y + max_y) // 2
                cx = (min_x + max_x) // 2
                hh = max_y - min_y + 1
                ww = max_x - min_x + 1

                max_dim = max(ww, hh)
                pad = int(max_dim * self.patch_padding)

                x1 = max(0, cx - pad)
                y1 = max(0, cy - pad)
                x2 = min(width, cx + pad)
                y2 = min(height, cy + pad)
                bboxes.append((x1, y1, x2, y2))

        if visualize:
            vis = image.copy()
            for (x1,y1,x2,y2) in bboxes:
                cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 3)
            plt.figure(figsize=(10,7))
            plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.title(f"ROI bboxes: {len(bboxes)}")
            plt.show()

        return bboxes


    def extract_patches(self, image: np.ndarray, 
                       bboxes: List[Tuple[int, int, int, int]]) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Extract patches for each bounding box.
        
        Args:
            image: Input BGR image
            bboxes: List of bounding boxes (x1, y1, x2, y2)
            
        Returns:
            List of (patch, bbox) tuples
        """
        patches = []
        
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            patch = image[y1:y2, x1:x2]
            patches.append((patch, bbox))
        
        return patches
    
    def process_image(self, image_path: str, visualize: bool=True, felt_color: str='blue'):
        image_full = cv2.imread(image_path)
        if image_full is None:
            raise ValueError("could not load")

        mask = self.create_binary_mask(image_full, visualize=visualize, felt_color=felt_color)
        bboxes = self.detect_balls_by_islands(image_full, mask, visualize=visualize)

        patches = self.extract_patches(image_full, bboxes)
        return patches

    def classify_patches_with_yolo(self, patches: List[Tuple[np.ndarray, Tuple]], 
                                  yolo_model) -> List[dict]:
        """
        Classify each patch using YOLO model.
        
        Args:
            patches: List of (patch, bbox) tuples
            yolo_model: Your trained YOLO model
            
        Returns:
            List of detection results with ball type and location
        """
        results = []
        
        for i, (patch, bbox) in enumerate(patches):
            # Run YOLO inference on patch
            cv2.imshow("Evaluated Patch:", patch)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            # Before YOLO inference, resize to a standard size
            target_size = 640  # or whatever your model was trained on
            patch_resized = cv2.resize(patch, (target_size, target_size))
            cv2.imshow("Resize:", patch_resized)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            final_patch = extract_ball_only(patch_resized)
            cv2.imshow("Final with Blur", final_patch)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            predictions = yolo_model(final_patch, conf=0.1, verbose=False)
            
            result = {
                'patch_id': i,
                'bbox': bbox,  # Original image coordinates
                'patch': patch,
                'predictions': predictions  # Full YOLO output
            }
            results.append(result)
        
        return results

# Extract just the ball itself, removing background
def extract_ball_only(patch):
    """
    Create a clean crop with just the ball, similar to training data
    """
    # Create circular mask for the ball
    h, w = patch.shape[:2]
    center = (w//2, h//2)
    radius = min(w, h) // 3 - 80
    
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    
    # Apply mask to get just the ball
    ball_only = cv2.bitwise_and(patch, patch, mask=mask)
    
    # Replace background with solid gray (like training data)
    background = np.full_like(patch, (128, 128, 128))  # Gray background
    ball_with_gray_bg = np.where(mask[:,:,None] == 255, ball_only, background)
    
    return ball_with_gray_bg

if __name__ == "__main__":
    # Initialize detector with connected components approach
    detector = PoolBallDetector(
        min_area=5000,      # Adjust based on your image resolution
        max_area=50000,     # Adjust to filter out large artifacts
        patch_padding=1.2   # 20% padding around detected region
    )
    
    # Process image
    patches = detector.process_image(
        '/Users/themaxroberts/Desktop/Academics/Fall 2025/CS485 CV/Final Project/test-images/MultiBallTest.jpg', 
        visualize=True, 
        felt_color='gray'
    )
    
    # Load your YOLO model
    from ultralytics import YOLO
    yolo_model = YOLO('models/ball_classifier.pt')
    
    # Classify patches
    print("classifying patches...")
    results = detector.classify_patches_with_yolo(patches, yolo_model)
    
    # Print results
    for result in results:
        predictions = result['predictions']
        
        # YOLO has a summary method
        print(f"\nBall {result['patch_id']}: BBox={result['bbox']}")
        print(predictions[0].verbose())  # Prints formatted results