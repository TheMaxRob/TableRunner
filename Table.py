from enum import Enum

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
        return f"Ball({self.number}, at {self.location})"

    def __getstate__(self):
        # Return only safe, copyable fields
        return {
            'location': self.location,
            'classification': self.classification,
            'number': self.number
        }

    def __setstate__(self, state):
        self.location = state['location']
        self.classification = state['classification']
        self.number = state['number']

class Table:
    def __init__(self, shooter):
        self.balls = [None]*16 # list to hold ball objects (cue ball is 0 index)
        self.shooter = shooter # stripe or solid player
        self.width = 2.84
        self.height = 1.42
        self.solids = 0
        self.stripes = 0

    def add_ball(self, ball: Ball):
        if ball.number is None:
            return
        if 0 <= ball.number < 16:
            self.balls[ball.number] = ball
        if ball.classification == BallType.SOLID:
            self.solids += 1
        if ball.classification == BallType.STRIPE:
            self.stripes += 1

    def __getstate__(self):
        # Only copy primitive attributes and balls
        return {
            'balls': self.balls,
            'shooter': self.shooter,
            'width': self.width,
            'height': self.height,
            'solids': self.solids,
            'stripes': self.stripes
        }

    def __setstate__(self, state):
        self.balls = state['balls']
        self.shooter = state['shooter']
        self.width = state['width']
        self.height = state['height']
        self.solids = state['solids']
        self.stripes = state['stripes']


    def __repr__(self):
        return f"Table({len(self.balls)} balls)"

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
        (width/2.0, -0.04),
        (width/2.0, height+0.04),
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
    pockets = _pockets_6(width, height) # if use_six_pockets else [(0,0),(width,0),(0,height),(width,height)]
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
