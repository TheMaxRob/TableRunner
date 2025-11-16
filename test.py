import copy
from Table import Table, Ball, BallType
from ShotCalculator import ShotCalculator
from transpose import transpose

def build_test_table_1():
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height
    r = 0.028575

    cue = Ball((0.55, H * 0.50), BallType.CUE, 0)
    table.add_ball(cue)

    wall_thickness = 0.05
    inset = wall_thickness * 0.5 + r * 0.8
    catch_y = H - inset
    table.add_ball(Ball((1.35, catch_y), BallType.SOLID, 1))

    table.add_ball(Ball((1.20, H * 0.25), BallType.SOLID, 2))
    table.add_ball(Ball((0.90, H * 0.375), BallType.STRIPE, 10))

    target_C = Ball((2.10, H * 0.70), BallType.SOLID, 3)
    table.add_ball(target_C)

    table.add_ball(Ball((1.85, H * 0.35), BallType.STRIPE, 11))
    table.add_ball(Ball((2.35, H * 0.60), BallType.STRIPE, 12))
    table.add_ball(Ball((2.60, H * 0.20), BallType.EIGHT, 8))
    return table

def build_test_table_3():
    table = Table(shooter=BallType.STRIPE)
    W, H = table.width, table.height
    r = 0.028575

    cue = Ball((2.2, 0.8), BallType.CUE, 0)
    table.add_ball(cue)

    target = Ball((1.5, 0.5), BallType.SOLID, 1)
    table.add_ball(target)

    table.add_ball(Ball((1.9, 0.4), BallType.STRIPE, 11))
    table.add_ball(Ball((2.4, 1.0), BallType.STRIPE, 12))
    table.add_ball(Ball((0.8, 0.9), BallType.EIGHT, 8))
    return table

def build_test_table_long_cuts():
    """Long-distance low-angle cuts to test aim precision decay."""
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height

    table.add_ball(Ball((0.3, H*0.7), BallType.CUE, 0))
    table.add_ball(Ball((1.5, H*0.55), BallType.SOLID, 1))
    table.add_ball(Ball((2.5, H*0.35), BallType.SOLID, 2))  # far & shallow cut
    table.add_ball(Ball((2.6, H*0.8), BallType.SOLID, 3))   # steep but long

    return table

def build_test_table_rail_shots():
    """Target balls close to rails — simulate cushion grazing."""
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height

    table.add_ball(Ball((0.4, H*0.5), BallType.CUE, 0))
    table.add_ball(Ball((1.0, 0.08), BallType.SOLID, 1))   # near bottom rail
    table.add_ball(Ball((1.0, H-0.08), BallType.SOLID, 2)) # near top rail
    table.add_ball(Ball((2.0, 0.08), BallType.SOLID, 3))   # bottom corner tight

    return table


def build_test_table_dual_pocket_options():
    """Ball can go to either top-right or bottom-right corner."""
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height

    cue = Ball((0.7, H*0.5), BallType.CUE, 0)
    target = Ball((1.6, H*0.5), BallType.SOLID, 1)
    table.add_ball(cue)
    table.add_ball(target)

    table.add_ball(Ball((1.3, H*0.65), BallType.STRIPE, 9))  # upper blocker
    table.add_ball(Ball((1.3, H*0.35), BallType.STRIPE, 10)) # lower blocker

    return table


import random
def build_test_table_random(n=10, seed=42):
    """Random scatter of balls across the table for general robustness."""
    random.seed(seed)
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height

    table.add_ball(Ball((random.uniform(0.3, W-0.3), random.uniform(0.3, H-0.3)), BallType.CUE, 0))
    for i in range(1, n+1):
        ball_type = BallType.SOLID if i % 2 else BallType.STRIPE
        table.add_ball(Ball((random.uniform(0.3, W-0.3), random.uniform(0.3, H-0.3)), ball_type, i))

    return table


def _pockets_6(width, height):
    return [
        (0.0, 0.0),
        (width, 0.0),
        (0.0, height),
        (width, height),
        (width / 2.0, 0.0),
        (width / 2.0, height),
    ]

def run_full_table_plan(calc: ShotCalculator, table: Table):
    print("\n Running Table!")
    png_state0 = table.render(out_path="run_state_0_initial.png")
    print("Saved:", png_state0)

    # Run planner
    best_score, best_path = calc.run_table()
    print(f"\nBest total difficulty: {best_score:.3f}")
    if not best_path:
        print("No feasible sequence found.")
        return

    print("Chosen sequence:")
    for i, (cue_ball, target_ball, pocket, power) in enumerate(best_path, 1):
        print(f"  {i}. cue -> {target_ball.number} ({target_ball.classification.value})  -> pocket {pocket}")

    # Replay and render each shot
    work = copy.deepcopy(table)
    for i, (cue_ball, target_ball, pocket, power) in enumerate(best_path, 1):
        cue_ball_work = next(b for b in work.balls if b and b.classification == BallType.CUE)
        target_ball_work = work.balls[target_ball.number] if target_ball and target_ball.number is not None else None
        if target_ball_work is None:
            print(f"[warn] target #{target_ball.number} missing before shot {i}, skipping.")
            continue

        made, cue_path, target_path, overrides = calc.simulate_shot(
            cue_ball_work, target_ball_work, pocket, return_paths=True, table_state=work, power=power
        )

        calc.apply_overrides_in_place(work, overrides)
        print(f"Shot {i}: {'MADE' if made else 'missed'} (target #{target_ball.number})")

        overlay = f"run_shot_{i:02d}_{'made' if made else 'miss'}.png"
        work.render_with_paths(cue_path, target_path, pocket=pocket, out_path=overlay, overrides=overrides)
        print("  Saved overlay:", overlay)

        after = f"run_state_{i:02d}_after.png"
        work.render(out_path=after)
        print("  Saved state:", after)

    print("\nDone.")


import datetime

def test_single_shot(calc, table, cue_num, target_num, pocket, power):
    print("\n=== Testing Single Shot ===")
    cue_ball = next(b for b in table.balls if b and b.number == cue_num)
    target_ball = next(b for b in table.balls if b and b.number == target_num)
    print("Target:", target_num)

    made, cue_path, target_path, overrides = calc.simulate_shot(
        cue_ball, target_ball, power, pocket, return_paths=True
    )
    
    result = "MADE" if made else "MISSED"
    print(f"Single Shot: {result} (target #{target_num})")

    # Save overlay regardless of success/failure
    overlay = f"single_shot_{target_num}_{'made' if made else 'miss'}.png"
    table.render_with_paths(cue_path, target_path, pocket=pocket, out_path=overlay, overrides=overrides)
    print("  Saved overlay:", overlay)

    # Append result to log file
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("shot_results.txt", "a") as f:
        f.write(f"[{timestamp}] Target #{target_num} | Pocket {pocket} | Result: {result}\n")

    return made

def build_test_table_cue_hits_eight_after_one():
    """
    Cue (0) -> 1 ball (solid) aimed into bottom-right pocket (width, 0),
    with 8 ball placed just behind the 1 ball so the cue contacts it
    after the shot. This tests that non-target collisions still update
    positions through overrides.
    """
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height

    # Cue roughly mid-table, aimed diagonally down-right
    cue = Ball((W * 0.40, H * 0.55), BallType.CUE, 0)
    table.add_ball(cue)

    # 1 ball slightly below and to the right of cue — direct path to corner
    one = Ball((W * 0.70, H * 0.65), BallType.SOLID, 1)
    table.add_ball(one)

    # 8 ball positioned *just beyond* the 1 along the same line toward pocket
    # So when cue follows through, it clips or nudges the 8
    eight = Ball((W * 0.72, H * 0.55), BallType.EIGHT, 8)
    table.add_ball(eight)

    return table


def main():
    #table = build_test_table_random()
    table = transpose("PoolTrain1.jpg", BallType.SOLID)
    calc = ShotCalculator(table)
    import Box2D
    print(Box2D.__version__)

    # Choose between full run or single test
    mode = input("Run mode (full/single)? ").strip().lower()
    if mode == "full":
        run_full_table_plan(calc, table)
    else:
        # Example: single shot from cue (0) to ball 1 toward top-right pocket
        pockets = _pockets_6(table.width, table.height)
        test_single_shot(calc, table, cue_num=0, target_num=2, pocket=pockets[0], power=1.0)  # top-right


if __name__ == "__main__":
    main()
