from Box2D import (
    b2World, b2Vec2, b2CircleShape, b2PolygonShape, b2BodyDef,
    b2ContactListener, b2RayCastCallback
)
import math
from enum import Enum
from CollisionListener import CollisionListener

class BallType(Enum):
    SOLID = "solid"
    STRIPE = "stripe"
    CUE = "cue"
    EIGHT = "eight"

class Ball:
    def __init__(self, location, classification: BallType, number):
        self.location = location  # (x, y) coordinates on table
        self.classification = classification
        self.number = number
        

    def __repr__(self):
        return f"Ball({self.classification.value}, at {self.location})"

class Table:
    def __init__(self, shooter):
        self.balls = [None]*16 # list to hold ball objects (cue ball is 0 index)
        self.shooter = shooter # stripe or solid player
        self.width = 2.84
        self.height = 1.42

    def add_ball(self, ball: Ball):
        if ball.number is None:
            return
        if 0 <= ball.number < 16:
            self.balls[ball.number] = ball


    def __repr__(self):
        return f"Table({len(self.balls)} balls)"
    
    def simulate_shot(self, cue_ball, target_ball, pocket, return_paths=False):
        """
        Simulate one shot without mutating the logical table.
        Returns:
        - if return_paths: (made: bool, cue_path: list[(x,y)], target_path: list[(x,y)], overrides: dict[int -> (x,y)|None])
        - else:            (made: bool)
        overrides:
        cue_ball.number   -> (x,y)
        target_ball.number-> (x,y) if not pocketed; None if pocketed
        """
        # --- local physical constants ---
        wall_thickness = 0.05
        ball_radius    = 0.028575
        pocket_radius  = 0.060
        cue_power_mps  = 2.0
        dt             = 1.0 / 120.0
        steps          = 3000

        # --- build world + listener ---
        world = b2World(gravity=(0, 0), doSleep=True)
        listener = CollisionListener()
        world.contactListener = listener

        table_w, table_h = self.width, self.height

        # --- rails ---
        def add_wall(x, y, w, h, label):
            body = world.CreateStaticBody(
                position=(x, y),
                shapes=b2PolygonShape(box=(w * 0.5, h * 0.5))
            )
            body.userData = label
            return body

        add_wall(table_w * 0.5, 0.0,        table_w, wall_thickness, "rail_bottom")
        add_wall(table_w * 0.5, table_h,    table_w, wall_thickness, "rail_top")
        add_wall(0.0,           table_h*0.5, wall_thickness, table_h, "rail_left")
        add_wall(table_w,       table_h*0.5, wall_thickness, table_h, "rail_right")

        # --- pocket capture geometry (inset inside the rails) ---
        def _catch_center_for_corner(pocket_xy):
            px, py = pocket_xy
            inset = wall_thickness * 0.5 + ball_radius * 0.8  # tuned: inside rail, near mouth
            cx = inset if px <= 0.0 else (table_w - inset)
            cy = inset if py <= 0.0 else (table_h - inset)
            return cx, cy

        catch_px, catch_py = _catch_center_for_corner(pocket)
        capture_r = ball_radius * 1.35  # generous "fall" radius; tune as you like


        # --- balls ---
        def create_ball(x, y, label):
            body_def = b2BodyDef()
            body_def.type = 2  # dynamic
            body_def.position = (x, y)
            body = world.CreateBody(body_def)
            shape = b2CircleShape(radius=ball_radius)
            body.CreateFixture(shape=shape, density=1.0, friction=0.02, restitution=0.95)
            body.userData = label
            body.linearDamping  = 0.40
            body.angularDamping = 0.40
            return body

        cue    = create_ball(*cue_ball.location,    label="cue")
        target = create_ball(*target_ball.location, label="target")

        # --- aim cue at target ---
        dx = target.position.x - cue.position.x
        dy = target.position.y - cue.position.y
        dist = math.hypot(dx, dy)
        if dist == 0.0:
            if return_paths:
                return False, [], [], {cue_ball.number: cue_ball.location, target_ball.number: target_ball.location}
            return False
        direction = b2Vec2(dx / dist, dy / dist)
        cue.linearVelocity = direction * cue_power_mps

        cue_path, target_path = [], []
        made = False

        for _ in range(steps):
            world.Step(dt, 10, 10)
            world.ClearForces()

            cue_path.append((cue.position.x, cue.position.y))
            target_path.append((target.position.x, target.position.y))

            # pocket check for target
            tx, ty = target.position.x, target.position.y
            if math.hypot(catch_px - tx, catch_py - ty) < capture_r:
                made = True
                overrides = {
                    cue_ball.number: (cue.position.x, cue.position.y),
                    target_ball.number: None
                }
                if return_paths:
                    return True, cue_path, target_path, overrides
                return True

            # early stop if both stopped
            if cue.linearVelocity.length < 0.01 and target.linearVelocity.length < 0.01:
                break

        # Miss: return final positions as overrides
        overrides = {
            cue_ball.number: (cue.position.x, cue.position.y),
            target_ball.number: (target.position.x, target.position.y)
        }
        if return_paths:
            return False, cue_path, target_path, overrides
        return False


    def simulate_shots(self, cue_ball: Ball, target_ball: Ball, pocket: tuple, return_paths=True):
        # Simulate several angles around direct line
        # Pasing for now because I'm not smart enough to implement the vectors
        return self.simulate_shot(cue_ball, target_ball, pocket, return_paths=return_paths)
        
        # angles = [-20, -15, -10, -5, 0, 5, 10, 15, 20]

        # for angle in angles:
        #     # Rotate direction by angle
        #     rad = math.radians(angle)
        #     cos_a = math.cos(rad)
        #     sin_a = math.sin(rad)

        #     dx = target_ball.location[0] - cue_ball.location[0]
        #     dy = target_ball.location[1] - cue_ball.location[1]

        #     rotated_dx = dx * cos_a - dy * sin_a
        #     rotated_dy = dx * sin_a + dy * cos_a

        #     distance = math.sqrt(rotated_dx**2 + rotated_dy**2)
        #     direction = b2Vec2(rotated_dx/distance, rotated_dy/distance)

        #     # Set cue ball velocity
        #     cue_ball_velocity = direction * 4.0

        #     # Simulate shot with this velocity
        #     if self.simulate_shot(cue_ball, target_ball, pocket):
        #         return True


    # Will implement several spin options for each shot
    def simulate_spins(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
        pass

    # ---------- Rendering ----------
    def render(self, out_path="table_state.png", annotate=True, use_six_pockets=True, show=False, overrides=None):
        fig, ax = plt.subplots(figsize=(10,5))
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(0, self.width); ax.set_ylim(0, self.height)
        ax.set_xticks([]); ax.set_yticks([])
        _draw_table(ax, self.width, self.height, use_six_pockets=use_six_pockets)
        _draw_balls(ax, self.balls, annotate=annotate, overrides=overrides)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        if show: plt.show()
        plt.close(fig)
        return out_path

    def render_with_paths(self, cue_path, target_path, pocket=None,
                          out_path="shot_overlay.png", annotate=True, use_six_pockets=True, show=False, overrides=None):
        fig, ax = plt.subplots(figsize=(10,5))
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(0, self.width); ax.set_ylim(0, self.height)
        ax.set_xticks([]); ax.set_yticks([])
        _draw_table(ax, self.width, self.height, use_six_pockets=use_six_pockets)
        _draw_balls(ax, self.balls, annotate=annotate, overrides=overrides)
        _draw_paths(ax, cue_path, target_path)
        if pocket is not None:
            ax.scatter([pocket[0]], [pocket[1]], marker='x', s=80, color="#222222")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        if show: plt.show()
        plt.close(fig)
        return out_path


# --- Rendering helpers ---
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

POCKET_RADIUS = 0.06
BALL_RADIUS   = 0.028575

# --- Rendering helpers (top-level) ---
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

POCKET_RADIUS = 0.06
BALL_RADIUS   = 0.028575
# --- Rendering helpers (top-level) ---
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

POCKET_RADIUS = 0.06
BALL_RADIUS   = 0.028575

def _pockets_6(width, height):
    return [
        (0.0, 0.0),
        (width, 0.0),
        (0.0, height),
        (width, height),
        (width/2.0, 0.0),
        (width/2.0, height),
    ]

def _ball_color(ball):
    name = ball.classification.name
    if name == "CUE":    return "#ffffff"
    if name == "EIGHT":  return "#000000"
    if name == "SOLID":  return "#2f6fed"
    if name == "STRIPE": return "#f39c12"
    return "#bbbbbb"

def _draw_table(ax, width, height, use_six_pockets=True):
    ax.add_patch(Rectangle((0,0), width, height,
                           linewidth=2, edgecolor="#2b2b2b", facecolor="#0b5d2a"))
    pockets = _pockets_6(width, height) if use_six_pockets else [(0,0),(width,0),(0,height),(width,height)]
    for (px,py) in pockets:
        ax.add_patch(Circle((px,py), POCKET_RADIUS, color="#111111"))
    return pockets

def _draw_balls(ax, balls, annotate=True, overrides=None):
    """
    overrides: dict[int -> (x,y) | None]
      - If value is (x,y): draw ball at that position instead of its logical table position.
      - If value is None: hide this ball (e.g., pocketed in this simulated outcome).
    """
    overrides = overrides or {}
    for b in balls:
        if b is None:
            continue
        # Apply override
        if b.number in overrides:
            if overrides[b.number] is None:
                continue  # hidden (e.g., pocketed)
            x, y = overrides[b.number]
        else:
            x, y = b.location

        color = _ball_color(b)
        ax.add_patch(Circle((x,y), BALL_RADIUS, facecolor=color, edgecolor="#333333", linewidth=1.2))
        if annotate:
            txt_color = "#ffffff" if color in ("#000000", "#2f6fed", "#f39c12") else "#000000"
            ax.text(x, y, str(b.number), ha="center", va="center", fontsize=8, color=txt_color, weight="bold")

def _draw_paths(ax, cue_path=None, target_path=None):
    if cue_path and len(cue_path) > 1:
        cx = [p[0] for p in cue_path]; cy = [p[1] for p in cue_path]
        ax.plot(cx, cy, linewidth=1.5, label="cue path")
    if target_path and len(target_path) > 1:
        tx = [p[0] for p in target_path]; ty = [p[1] for p in target_path]
        ax.plot(tx, ty, linewidth=1.5, linestyle="--", label="target path")
    if (cue_path and len(cue_path)>0) or (target_path and len(target_path)>0):
        ax.legend()
