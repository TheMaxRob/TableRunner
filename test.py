# sample_position.py (or bottom of game.py under if __name__ == "__main__":)

from Table import Table, Ball, BallType
from ShotCalculator import ShotCalculator  # adjust import path if needed

def create_sample_table():
    # Shooter: choose who you are (SOLID or STRIPE). Keep this consistent with your scoring logic.
    table = Table(shooter=BallType.SOLID)

    # Convenience
    W, H = getattr(table, "width", 2.84), getattr(table, "height", 1.42)
    r = 0.028575   # ball radius
    pad = 2.2*r    # extra spacing to avoid overlaps

    # --- Cue ball (number 0) ---
    # Place cue slightly left of center, mid-table
    cue_xy = (0.55, H/2)
    table.add_ball(Ball(cue_xy, BallType.CUE, 0))

    # --- Arrange remaining balls in a neat, non-overlapping scatter on right half ---
    # Numbers: 1–7 solids, 8 = eight, 9–15 stripes
    # We'll lay them on a gentle grid with safe spacing
    start_x = 1.40
    start_y = 0.40
    dx = 0.095       # > diameter (0.057) to avoid overlap
    dy = 0.095

    # Pre-assign ball numbers and their types
    def ball_type(num):
        if num == 8:
            return BallType.EIGHT
        return BallType.SOLID if 1 <= num <= 7 else BallType.STRIPE

    # 5 columns x 3 rows (enough spots for 15 balls). Skip one cell for visual variety.
    grid = []
    for ci in range(5):
        for ri in range(3):
            grid.append((
                min(start_x + ci*dx, W - r - pad),
                min(start_y + ri*dy, H - r - pad),
            ))

    # Place balls 1..15
    num = 1
    for (x, y) in grid:
        if num > 15:
            break
        # Avoid exact mid-line with a tiny stagger
        y = y + (0.015 if num % 2 == 0 else 0.0)
        table.add_ball(Ball((x, y), ball_type(num), num))
        num += 1

    return table

def print_table_state(table: Table):
    print("=== Current Table State ===")
    for b in table.balls:
        if b is None: 
            continue
        print(f"Ball #{b.number:>2}  {b.classification.value:>6}  at {tuple(round(v, 3) for v in b.location)}")

def demo():
    table = create_sample_table()
    # Save the current layout
    png_state = table.render(out_path="state.png")
    print("Saved:", png_state)

    # Simulate one shot and overlay paths
    corners = [(0.0, 0.0), (table.width, 0.0), (0.0, table.height), (table.width, table.height)]
    cue_ball = next(b for b in table.balls if b and b.classification == BallType.CUE)
    first_solid = next(b for b in table.balls if b and b.classification == BallType.SOLID)
    pocket = corners[-1]

    table.render(out_path="state_before.png")

    made, cue_path, target_path, overrides = table.simulate_shots(
        cue_ball, first_solid, pocket, return_paths=True
    )

    # Save post-shot state WITHOUT mutating table, using overrides
    table.render(out_path="state_after.png", overrides=overrides)
    table.render_with_paths(cue_path, target_path, pocket=pocket,
                            out_path="shot_overlay.png", overrides=overrides)

    print("Shot:", "MADE" if made else "MISSED")

def demo_make_shot():
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height

    # Recompute the same inset the sim uses (must match!)
    wall_thickness = 0.05
    ball_radius = 0.028575
    inset = wall_thickness * 0.5 + ball_radius * 0.8

    # Target the TOP-RIGHT corner pocket (logical corner = (W, H))
    pocket = (W, H)
    catch_y = H - inset  # same y as capture-circle center

    # Place balls on a horizontal line into that pocket
    cue_pos    = (1.20, catch_y)
    target_pos = (W - 0.25, catch_y)

    cue_ball = Ball(cue_pos, BallType.CUE, 0)
    target_ball = Ball(target_pos, BallType.SOLID, 1)
    table.add_ball(cue_ball); table.add_ball(target_ball)

    made, cue_path, target_path, overrides = table.simulate_shots(
        cue_ball, target_ball, pocket, return_paths=True
    )
    print("Shot result:", "MADE" if made else "MISSED")

    table.render(out_path="make_state_before.png")
    table.render(out_path="make_state_after.png", overrides=overrides)
    table.render_with_paths(cue_path, target_path, pocket=pocket,
                            out_path="make_shot_overlay.png", overrides=overrides)


if __name__ == "__main__":
    demo_make_shot()
