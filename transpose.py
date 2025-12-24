import cv2 as cv
import numpy as np
from Table import Table, Ball, BallType
from ultralytics import YOLO
from BallCorrector import BallCorrector

def find_table(img):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

    # Broad blue range
    lower_blue = np.array([90, 50, 30])
    upper_blue = np.array([130, 255, 255])
    mask = cv.inRange(hsv, lower_blue, upper_blue)

    # Cleanup to get a smooth table contour
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((25,25), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((15,15), np.uint8))

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv.contourArea, reverse=True)
    table = contours[0]

    peri = cv.arcLength(table, True)
    approx = cv.approxPolyDP(table, 0.02 * peri, True)

    if len(approx) != 4:
        raise ValueError(f"Table contour does not have 4 corners, got {len(approx)}")

    corners = approx.reshape(4,2).astype(np.float32)
    corners = order_corners(corners)
    return corners, mask


def mask_table_region(img, corners, shrink_px=1000):
    """
    Make two masks:
      - table_mask: full table
      - inner_mask: eroded table (to avoid rails/pockets)
    """
    h, w = img.shape[:2]
    table_mask = np.zeros((h, w), dtype=np.uint8)
    cv.fillPoly(table_mask, [corners.astype(np.int32)], 255)

    # Erode to avoid rails & pocket/shadow edges
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (100, 100))
    inner_mask = cv.erode(table_mask, kernel)

    # Table-only image (full mask, not eroded)
    table_only = cv.bitwise_and(img, img, mask=table_mask)

    return table_only, table_mask, inner_mask

def debug_blue_mask(img):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

    # Felt range (first guess — wide)
    lower_blue = np.array([70, 20, 20])
    upper_blue = np.array([150, 255, 255])
    blue_mask = cv.inRange(hsv, lower_blue, upper_blue)

    # Show mask next to original
    mask_bgr = cv.cvtColor(blue_mask, cv.COLOR_GRAY2BGR)
    combined = np.hstack([img, mask_bgr])

    cv.imshow("BLUE MASK DEBUG (white = felt)", combined)
    cv.waitKey(0)
    cv.destroyAllWindows()

def mask_pockets(mask, corners):
    """
    Removes pocket regions from the mask using actual
    pocket positions computed directly from table corners.
    """
    pocket_radius_px = 120  # tune this (50–120 depending on image)

    # unpack corners (already ordered TL, TR, BR, BL)
    TL, TR, BR, BL = corners.astype(int)

    # side pockets = midpoints of long rails
    side_top    = ((TL[0] + TR[0]) // 2, (TL[1] + TR[1]) // 2)
    side_bottom = ((BL[0] + BR[0]) // 2, (BL[1] + BR[1]) // 2)

    pocket_points = [
        tuple(TL),
        tuple(TR),
        tuple(BR),
        tuple(BL),
        side_top,
        side_bottom,
    ]

    # apply mask
    for (px, py) in pocket_points:
        cv.circle(mask, (px, py), pocket_radius_px, 0, -1)

    return mask

def point_in_polygon(x, y, corners):
    """Check if point (x,y) is inside the polygon defined by corners"""
    return cv.pointPolygonTest(np.array(corners, dtype=np.float32), (x, y), False) >= 0


def too_close_to_edge(x, y, min_dist_px, corners):
    
    # Distance from (x,y) to polygon edges
    for i in range(len(corners)):
        p1 = corners[i]
        p2 = corners[(i + 1) % len(corners)]

        # Line distance formula
        dist = abs((p2[1] - p1[1]) * x -
                   (p2[0] - p1[0]) * y +
                   p2[0]*p1[1] - p2[1]*p1[0]) / \
               np.hypot(p2[1] - p1[1], p2[0] - p1[0])

        if dist < min_dist_px:
            return True

    return False

def detect_balls_all_blobs(img, corners):
    # Mask table region
    table_only, table_mask, inner_mask = mask_table_region(img, corners, shrink_px=1000)

    hsv = cv.cvtColor(table_only, cv.COLOR_BGR2HSV)
    H, S, V = cv.split(hsv)

    # Felt range mask (NOTE: your H-range is wrong; see below)
    felt = (H >= 100) & (H <= 110)

    # Create color debug vis
    debug_vis = np.zeros_like(table_only)  # 3-channel image
    debug_vis[felt] = (0, 255, 0)

    # cv.imshow("Felt Debug", debug_vis)
    # cv.waitKey(0)
    # cv.destroyAllWindows()

    # Anything not blue is candidate blob
    non_blue = cv.bitwise_not(felt.astype(np.uint8)*255)


    # Restrict to inner table
    non_blue = cv.bitwise_and(non_blue, non_blue, mask=inner_mask)
    cv.imshow("Felt Debug", non_blue)
    cv.waitKey(0)
    cv.destroyAllWindows()

    # Remove pockets
    non_blue = mask_pockets(non_blue, corners)
    cv.imshow("Felt Debug", non_blue)
    cv.waitKey(0)

    # Morphology to unify blobs
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13,13))
    clean = cv.morphologyEx(non_blue, cv.MORPH_OPEN, kernel)
    clean = cv.morphologyEx(clean, cv.MORPH_CLOSE, kernel)
    

    # Find all blobs
    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    detected = []
    out = img.copy()

    for c in contours:
        (blob_x, blob_y), blob_r = cv.minEnclosingCircle(c)
        blob_x, blob_y, blob_r = int(blob_x), int(blob_y), int(blob_r)

        if point_in_polygon(blob_x, blob_y, corners):
            if blob_r < 25: 
                continue
            
            y1 = int(blob_y - 1.5*blob_r)
            y2 = int(blob_y + 1.5*blob_r)
            x1 = int(blob_x - 1.5*blob_r)
            x2 = int(blob_x + 1.5*blob_r)
            patch = img[y1:y2, x1:x2]
            cv.imshow("Patch", patch)
            cv.waitKey(0)
            cv.destroyAllWindows()
            gray_patch = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
            gray_patch = cv.GaussianBlur(gray_patch, (9, 9), 2)
            
            expected_min = max(int(blob_r * 0.4), 8)
            expected_max = min(int(blob_r * 1.5), 80)

            circles = cv.HoughCircles(
                gray_patch,
                cv.HOUGH_GRADIENT,
                dp=1.2,
                minDist=int(blob_r * 0.8),
                param1=80,   
                param2=40,
                minRadius=35,
                maxRadius=expected_max
            )

            if circles is not None:
                for circle in circles[0]:
                    cx_patch, cy_patch, cr = circle
                    cx_patch, cy_patch, cr = int(cx_patch), int(cy_patch), int(cr)
                    
                    # Convert patch coords to image coords
                    cx_img = x1 + cx_patch
                    cy_img = y1 + cy_patch
                    
                    detected.append((cx_img, cy_img, cr))
                    
                    cv.circle(out, (cx_img, cy_img), cr, (0,255,0), 2)
                    cv.circle(out, (cx_img, cy_img), 3, (0,0,255), -1)
            else:
                # If no circles found, just use the blob center
                detected.append((blob_x, blob_y, blob_r))
                cv.circle(out, (blob_x, blob_y), blob_r, (255,0,0), 2)
        print(f"Detected {len(detected)} blobs after removing pockets.")

    cv.imshow("ALL BLOBS (POCKETS REMOVED)", out)
    cv.waitKey(0)
    cv.destroyAllWindows()

    return detected



def classify_ball(img, x, y, r):

    
    
    # Run YOLO detection on patch
    # model = YOLO("models/ball_classifier.pt")
    # results = model.predict(
    #     patch, 
    #     conf=0.15,      # Lower confidence threshold
    #     iou=0.5,
    #     imgsz=640,      # Match training size
    #     verbose=False
    # )
    
    # # Check for detections
    # if results and results[0].boxes and len(results[0].boxes) > 0:
    #     # Get highest confidence detection
    #     best_box = max(results[0].boxes, key=lambda b: b.conf[0])
    #     cls_id = int(best_box.cls[0])
    #     class_name = model.names[cls_id]
    #     conf = float(best_box.conf[0])
        
    #     print(f"Detected: {class_name} (conf: {conf:.2f})")
        
    #     # Map to BallType
    #     if class_name == "cue" or class_name == "00Ball":
    #         return BallType.CUE
    #     elif class_name == "08Ball" or class_name == "black":
    #         return BallType.EIGHT
    #     elif class_name == "stripe":
    #         return BallType.STRIPE
    #     elif class_name == "solid":
    #         return BallType.SOLID
    #     elif class_name in ["09Ball", "10Ball", "11Ball", "12Ball", "13Ball", "14Ball", "15Ball"]:
    #         return BallType.STRIPE
    #     elif class_name in ["01Ball", "02Ball", "03Ball", "04Ball", "05Ball", "06Ball", "07Ball"]:
    #         return BallType.SOLID
    #     else:
    #         print(f"Unknown class: {class_name}, falling back to HSV")
    # else:
    #     print("No results from YOLO")
    
    h, w = img.shape[:2]
    # Fallback to HSV classification
    x1, x2 = max(0, int(x - r)), min(w, int(x + r))  
    y1, y2 = max(0, int(y - r)), min(h, int(y + r))
    patch = img[y1:y2, x1:x2]

    # Compute circle center relative to patch
    cx = x - x1
    cy = y - y1

    # Create circular mask
    circle_mask = np.zeros((patch.shape[0], patch.shape[1]), dtype=np.uint8)
    cv.circle(circle_mask, (int(cx), int(cy)), int(r), 255, -1)
    circle_pixels = circle_mask == 255

    # Convert to HSV
    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    H, S, V = cv.split(hsv)

    # Example: eight-ball detection using circle only
    dark_ratio = np.mean(((V < 110) & (S < 90))[circle_pixels])
    cue_ratio  = np.mean(((V > 180) & (S < 70))[circle_pixels])

    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    H, S, V = cv.split(hsv)

    # Eight ball
    #dark_ratio = np.mean((V < 110) & (S < 90))
    print("dark_ratio:", dark_ratio)
    if dark_ratio > 0.35:
        return BallType.EIGHT

    # Cue ball
    #cue_mask = (V > 180) & (S < 70)
    #cue_ratio = np.mean(cue_mask)
    print("cue_ratio:", cue_ratio)
    if cue_ratio > 0.55:
        return BallType.CUE

    color_ranges = {
        "yellow":  (
            (10, 30, 105, 200),   # H low, H high, S low, S high
        ),
        "blue":    (
            (95, 125, 70, 255),
        ),
        "red":     (
            (0, 10, 120, 255),   # lower red
            (150, 179, 120, 255) # upper red wraparound
        ),
        "orange":  (
            (10, 20, 100, 255),
        ),
        "green": (
            (85, 110, 25, 255), 
        ),
        "purple": ((115, 155, 20, 200),),
    }

    # Determine dominant color
    best_color = None
    best_ratio = 0

    for color, ranges in color_ranges.items():
        mask = np.zeros_like(H, dtype=bool)

        for (h_low, h_high, s_low, s_high) in ranges:
            mask |= ((H >= h_low) & (H <= h_high) &
                    (S >= s_low) & (S <= s_high))

        ratio = np.mean(mask)

        if ratio > best_ratio:
            best_ratio = ratio
            best_color = color

    if best_color is None:
        print("no dominant color detected")
        return BallType.SOLID
    
    if best_ratio < 0.25 and cue_ratio > 0.2:
        return BallType.CUE

    print("Best color:", best_color, "Ratio:", best_ratio)

    return BallType.SOLID if best_ratio > 0.50 else BallType.STRIPE


def build_felt_mask(hsv, table_mask):
    """
    Automatically learns the felt color from the table region.
    Produces a very tight inlier band around felt color.
    """
    H, S, V = cv.split(hsv)

    # sample only pixels inside the table region
    ys, xs = np.where(table_mask == 255)
    sample_idx = np.random.choice(len(xs), size=min(5000, len(xs)), replace=False)

    sampled_H = H[ys[sample_idx], xs[sample_idx]]
    sampled_S = S[ys[sample_idx], xs[sample_idx]]
    sampled_V = V[ys[sample_idx], xs[sample_idx]]

    # compute felt medians
    h_med = np.median(sampled_H)
    s_med = np.median(sampled_S)
    v_med = np.median(sampled_V)

    # tight tolerance
    h_tol = 12     # hue tolerance
    s_tol = 40     # sat tolerance
    v_tol = 60     # value tolerance

    lower = np.array([h_med - h_tol, max(0, s_med - s_tol), max(0, v_med - v_tol)])
    upper = np.array([h_med + h_tol, min(255, s_med + s_tol), min(255, v_med + v_tol)])

    return cv.inRange(hsv, lower.astype(np.uint8), upper.astype(np.uint8)),


def remove_number_spot(S, V):
    # very bright + low saturation identifies the number
    white_spot = ((V > 200) & (S < 80)).astype(np.uint8) * 255

    contours, _ = cv.findContours(white_spot, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None  # no number region detected

    # pick largest bright spot
    c = max(contours, key=cv.contourArea)
    area = cv.contourArea(c)

    # reject too-small or too-large bright regions
    if area < 10 or area > 150:
        return None

    mask = np.zeros_like(white_spot)
    cv.drawContours(mask, [c], -1, 255, thickness=-1)
    return mask

    

def center_crop(patch, frac=0.65):
    h, w = patch.shape[:2]
    ch = int(h * frac)
    cw = int(w * frac)
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    return patch[y1:y1+ch, x1:x1+cw]


def get_homography(corners, W=800, H=1600):
    dst = np.array([
        [0, 0],
        [W, 0],
        [W, H],
        [0, H]
    ], dtype=np.float32)

    Hmat = cv.getPerspectiveTransform(corners, dst)
    return Hmat

def warp_point(Hmat, pt):
    src = np.array([[pt]], dtype=np.float32)  # shape (1,1,2)
    warped = cv.perspectiveTransform(src, Hmat)
    return warped[0][0]  # (x,y)


def transpose_balls(img, balls, corners, shooter):
    TABLE_LONG = 2.84
    TABLE_SHORT = 1.42
    W, H = 800, 1600  # warped table size for homography

    Hmat = get_homography(corners, W, H)
    table = Table(shooter=shooter)

    # For debugging
    orig_base = img.copy()
    topdown_debug = np.zeros((H, W, 3), dtype=np.uint8)

    for i, (x, y, r) in enumerate(balls):

        kind = classify_ball(img, x, y, r)

        # Warp from original image → top-down pixels
        wx, wy = warp_point(Hmat, (x, y))

        # Convert to meters for Table
        mx = (wx / W) * TABLE_SHORT
        my = (wy / H) * TABLE_LONG

        if kind == BallType.CUE:
            print("cue ball stored")
            ball = Ball((my, mx,), kind, 0)
        else:
            ball = Ball((my, mx), kind, i+1)
        table.add_ball(ball)
        print(f"Ball {i}: img=({x},{y}), warped=({wx:.2f},{wy:.2f}), meters=({mx:.3f},{my:.3f}), type={kind}")

        # DEBUG VISUALIZATION

        # Draw each ball on a top-down canvas
        tx = int(wx)
        ty = int(wy)
        cv.circle(topdown_debug, (tx, ty), 15, (0, 255, 255), 2)
        cv.putText(topdown_debug, f"{i}", (tx - 10, ty - 20),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # See which ball is being considered
        dbg_orig = orig_base.copy()
        cv.circle(dbg_orig, (int(x), int(y)), int(r), (0, 255, 0), 2)
        cv.putText(dbg_orig, f"id {i} {kind.name}",
                   (int(x) - 40, int(y) - int(r) - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv.imshow("Original - current ball", dbg_orig)
        cv.waitKey(0)

    return table


def order_corners(pts):
    # pts: shape (4,2)
    rect = np.zeros((4,2), dtype=np.float32)
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left (smallest x+y)
    rect[2] = pts[np.argmax(s)]   # bottom-right (largest x+y)

    diff = np.diff(pts, axis=1)   # (y - x)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect

    
def transpose(path, shooter):
    img = cv.imread(path)
    corners, table_mask = find_table(img)
    print("Corners:", corners)
    balls = detect_balls_all_blobs(img, corners)
    
    table = transpose_balls_interactive(img, balls, corners, shooter=shooter)
    return table


def correct_ball_classifications(img, balls_with_types):
    """
    Show interactive UI for correcting ball classifications.
    
    Args:
        img: Original image
        balls_with_types: list of (x, y, r, ball_type)
    
    Returns:
        corrected list of (x, y, r, ball_type)
    """
    corrector = BallCorrector(img, balls_with_types)
    corrected_balls = corrector.run()
    return corrected_balls


# Example usage in your transpose_balls function:
def transpose_balls_interactive(img, balls, corners, shooter):
    """Modified version with interactive correction"""
    TABLE_LONG = 2.84
    TABLE_SHORT = 1.42
    W, H = 800, 1600
    
    # First, classify all balls automatically
    balls_with_types = []
    for x, y, r in balls:
        kind = classify_ball(img, x, y, r)
        balls_with_types.append((x, y, r, kind))
    
    # Show interactive correction UI
    print("\nReview and correct ball classifications...")
    print("Left click: cycle type | Right click: delete | 'q': done")
    corrected_balls = correct_ball_classifications(img, balls_with_types)
    
    # Now build the Table object with corrected classifications
    Hmat = get_homography(corners, W, H)
    table = Table(shooter=shooter)
    
    for i, (x, y, r, kind) in enumerate(corrected_balls):
        wx, wy = warp_point(Hmat, (x, y))
        mx = (wx / W) * TABLE_SHORT
        my = (wy / H) * TABLE_LONG
        
        if kind == BallType.CUE:
            ball = Ball((my, mx), kind, 0)
        else:
            ball = Ball((my, mx), kind, i+1)
        table.add_ball(ball)
    
    return table

