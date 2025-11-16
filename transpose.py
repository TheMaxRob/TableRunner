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


def mask_table_region(img, corners, shrink_px=40):
    """
    Make two masks:
      - table_mask: full table
      - inner_mask: eroded table (to avoid rails/pockets)
    """
    h, w = img.shape[:2]
    table_mask = np.zeros((h, w), dtype=np.uint8)
    cv.fillPoly(table_mask, [corners.astype(np.int32)], 255)

    # Erode to avoid rails & pocket/shadow edges
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (shrink_px, shrink_px))
    inner_mask = cv.erode(table_mask, kernel)

    # Table-only image (full mask, not eroded)
    table_only = cv.bitwise_and(img, img, mask=table_mask)

    return table_only, table_mask, inner_mask


def detect_balls(img, corners):
    # Mask Table
    table_only, table_mask, inner_mask = mask_table_region(img, corners, shrink_px=40)

    gray = cv.cvtColor(table_only, cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (9, 9), 1.5)

    rows = gray.shape[0]
    circles = cv.HoughCircles(
        gray,
        cv.HOUGH_GRADIENT,
        dp=1.2,
        minDist=70,
        param1=100,  # Canny threshold
        param2=22.5,   # Sensitivity
        minRadius=50,    
        maxRadius=65
    )

    detected = []
    out = img.copy()

    if circles is not None:
        circles = np.uint16(np.around(circles[0]))

        for (x, y, r) in circles:
            # Only accept circles whose center lies in the table
            if inner_mask[y, x] == 0:
                continue

            detected.append((int(x), int(y), int(r)))
            cv.circle(out, (int(x), int(y)), int(r), (0, 255, 0), 2)
            cv.circle(out, (int(x), int(y)), 2, (0, 0, 255), -1)

    # Debug views
    # cv.imshow("Table mask (full)", table_mask)
    # cv.imshow("Inner mask (eroded)", inner_mask)
    # cv.imshow("Gray (blurred)", gray)
    # cv.imshow("Balls Detected (Hough)", out)
    # cv.waitKey(0)
    # cv.destroyAllWindows()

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
    # Shrink radius to avoid shadows/pockets
    r = int(r * 0.95)
    h, w = img.shape[:2]

    x1, x2 = max(0, x-r), min(w, x+r)
    y1, y2 = max(0, y-r), min(h, y+r)
    patch = img[y1:y2, x1:x2]

    if patch.size == 0:
        return BallType.SOLID

    patch = center_crop(patch, frac=0.65)

    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    H, S, V = cv.split(hsv)

    # --- Eight ball ---
    dark_mask = (V < 120) & (S < 100)
    if np.mean(dark_mask) > 0.35:
        return BallType.EIGHT

    # --- Detect number circle for solids ---
    num_mask = remove_number_spot(S, V)
    debug_number_spot_visualization(patch, S, V, num_mask)


    white_mask = (S < 90) & (V > 150)

    if num_mask is not None:
        white_mask[num_mask == 255] = False

    white_ratio = np.mean(white_mask)

    # --- Cue ball ---
    if white_ratio > 0.55:
        return BallType.CUE

    # --- Stripe: white band + color ---
    has_white_band = white_ratio > 0.15
    has_color_body = np.mean((S > 80) & (V > 80)) > 0.10

    if has_white_band and has_color_body:
        return BallType.STRIPE

    return BallType.SOLID


def masked_white_ratio_with_number_removal(H, S, V, num_circle):
    h, w = S.shape
    white_mask = (S < 90) & (V > 170)

    if num_circle is not None:
        cx, cy, r = num_circle
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - cx)**2 + (yy - cy)**2)
        white_mask[dist < r] = False   # ignore number circle

    return np.mean(white_mask)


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

        # # Draw each ball on a top-down canvas
        # tx = int(wx)
        # ty = int(wy)
        # cv.circle(topdown_debug, (tx, ty), 15, (0, 255, 255), 2)
        # cv.putText(topdown_debug, f"{i}", (tx - 10, ty - 20),
        #            cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # # See which ball is being considered
        # dbg_orig = orig_base.copy()
        # cv.circle(dbg_orig, (int(x), int(y)), int(r), (0, 255, 0), 2)
        # cv.putText(dbg_orig, f"id {i} {kind.name}",
        #            (int(x) - 40, int(y) - int(r) - 10),
        #            cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # cv.imshow("Original - current ball", dbg_orig)
        # #cv.imshow("Top-down debug (all balls)", topdown_debug)
        # cv.waitKey(0)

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
    balls = detect_balls(img, corners)
    print("Balls Detected:", balls)
    table = transpose_balls(img, balls, corners, shooter=shooter)
    return table