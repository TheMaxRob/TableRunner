import cv2 as cv
import numpy as np
from Table import Table, Ball, BallType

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

        if not too_close_to_edge(blob_x, blob_y, 100, corners):
            if blob_r < 25: 
                continue
            
            y1 = int(blob_y - 1.5*blob_r)
            y2 = int(blob_y + 1.5*blob_r)
            x1 = int(blob_x - 1.5*blob_r)
            x2 = int(blob_x + 1.5*blob_r)
            patch = img[y1:y2, x1:x2]
            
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
                minRadius=expected_min,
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


def debug_number_spot_visualization(patch, S, V, num_mask):
    """
    Opens a window showing:
    - original patch
    - detected number spot
    - mask of number spot
    - white mask before/after removal
    """

    # ORIGINAL PATCH
    orig = patch.copy()

    # VERY BRIGHT WHITE-SPOT MASK (raw)
    raw_white_spot = ((V > 200) & (S < 80)).astype(np.uint8) * 255
    raw_white_spot_color = cv.cvtColor(raw_white_spot, cv.COLOR_GRAY2BGR)

    # NUMBER MASK COLORED
    if num_mask is not None:
        num_mask_color = cv.cvtColor(num_mask, cv.COLOR_GRAY2BGR)
        num_mask_color = cv.applyColorMap(num_mask_color, cv.COLORMAP_JET)
    else:
        num_mask_color = np.zeros_like(orig)

    # WHITE MASK BEFORE REMOVAL
    white_mask_before = ((S < 90) & (V > 170)).astype(np.uint8) * 255
    white_before_color = cv.cvtColor(white_mask_before, cv.COLOR_GRAY2BGR)

    # WHITE MASK AFTER REMOVAL
    white_mask_after = white_mask_before.copy()
    if num_mask is not None:
        white_mask_after[num_mask == 255] = 0
    white_after_color = cv.cvtColor(white_mask_after, cv.COLOR_GRAY2BGR)

    # STACK VISUALIZATIONS
    top = np.hstack([orig, raw_white_spot_color])
    bottom = np.hstack([num_mask_color, cv.applyColorMap(white_after_color, cv.COLORMAP_HOT)])

    debug_img = np.vstack([top, bottom])

    #cv.imshow("Number Patch Removal", debug_img)
    #cv.waitKey(0)
    #cv.destroyAllWindows()



def classify_ball(img, x, y, r):
    r = int(r * 0.9)  # shrink patch to avoid background
    h, w = img.shape[:2]

    x1, x2 = max(0, x - r), min(w, x + r)
    y1, y2 = max(0, y - r), min(h, y + r)
    patch = img[y1:y2, x1:x2]

    if patch.size == 0:
        return BallType.SOLID

    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    H, S, V = cv.split(hsv)

    # Eight ball
    dark_ratio = np.mean((V < 110) & (S < 90))
    if dark_ratio > 0.45:
        return BallType.EIGHT


    # Cue ball
    cue_mask = (V > 180) & (S < 70)
    cue_ratio = np.mean(cue_mask)

    if cue_ratio > 0.55:
        return BallType.CUE


    # Define ball colors
    color_ranges = {
        "yellow":  ((20, 35),),
        "blue":    ((100, 130),),
        "red":     ((0, 10), (170, 180)),  # wraparound hues
        "orange":  ((10, 20),),
        "green":   ((55, 85),),
        "purple":  ((135, 160),),
        "maroon":  ((160, 175),),
    }

    # Determine dominant color
    best_color = None
    best_ratio = 0

    for color, ranges in color_ranges.items():
        mask = np.zeros_like(H, dtype=bool)

        for (low, high) in ranges:
            mask |= (H >= low) & (H <= high)

        ratio = np.mean(mask)

        if ratio > best_ratio:
            best_ratio = ratio
            best_color = color

    # If no color dominates assume solid
    if best_color is None:
        return BallType.SOLID


    # Solids have 70–95% of pixels in their hue range (theoretically)
    # Stripes have ~20–45%

    if best_ratio > 0.60:
        # Solid ball
        return BallType.SOLID
    else:
        # Stripe ball
        return BallType.STRIPE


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

    # For debugging: base frames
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
        #cv.imshow("Top-down debug (all balls)", topdown_debug)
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
    table = transpose_balls(img, balls, corners, shooter=shooter)
    return table