# test_feasibility.py
import math
from Table import Table, Ball, BallType
from ShotCalculator import ShotCalculator  # your class above

def build_test_table():
    table = Table(shooter=BallType.SOLID)
    W, H = table.width, table.height
    r = 0.028575

    # Cue roughly left-middle
    cue = Ball((0.55, H*0.50), BallType.CUE, 0)
    table.add_ball(cue)

    # ---------- Shot A: Feasible straight-in ----------
    # Target A sits on a horizontal line aimed at top-right corner
    # We'll line it up roughly with the inset catch center you use in simulate_shot.
    wall_thickness = 0.05
    inset = wall_thickness * 0.5 + r * 0.8
    catch_y = H - inset
    target_A = Ball((1.35, catch_y), BallType.SOLID, 1)
    table.add_ball(target_A)

    # ---------- Shot B: Blocked on cue->target ----------
    # Put a solid that *would* be OK to the bottom-right pocket…
    target_B = Ball((1.20, H*0.25), BallType.SOLID, 2)
    table.add_ball(target_B)
    # …but insert a blocker exactly on the cue->target line
    blocker_on_ct = Ball((0.90, H*0.375), BallType.STRIPE, 10)  # not our suit, but still a physical blocker
    table.add_ball(blocker_on_ct)

    # ---------- Shot C: Long steep cut (likely infeasible) ----------
    target_C = Ball((2.10, H*0.70), BallType.SOLID, 3)
    table.add_ball(target_C)

    # Extra balls (noise)
    table.add_ball(Ball((1.85, H*0.35), BallType.STRIPE, 11))
    table.add_ball(Ball((2.35, H*0.60), BallType.STRIPE, 12))
    table.add_ball(Ball((2.60, H*0.20), BallType.EIGHT, 8))

    return table

def _pockets_6(width, height):
    return [
        (0.0, 0.0),
        (width, 0.0),
        (0.0, height),
        (width, height),
        (width/2.0, 0.0),
        (width/2.0, height),
    ]

def run():
    table = build_test_table()
    calc = ShotCalculator(table)

    # Render initial layout
    table.render(out_path="feas_state.png")
    print("Saved board: feas_state.png")

    # Enumerate and test feasibility
    cue = next(b for b in table.balls if b and b.classification == BallType.CUE)
    shots = []
    for b in table.balls:
        if not b or b.classification != table.shooter:
            continue
        for p in _pockets_6(table.width, table.height):
            ok = False
            try:
                ok = calc.shot_is_feasible(cue, b, p)
            except TypeError:
                # if you kept the (ok, info) return signature I suggested earlier:
                ok, _ = calc.shot_is_feasible(cue, b, p)
            shots.append((cue, b, p, ok))
            print(f"Ball {b.number} to pocket {p}: {'FEASIBLE' if ok else 'blocked/unreasonable'}")

    # Try to simulate the feasible ones and save overlays
    idx = 0
    for cue_ball, target_ball, pocket, ok in shots:
        if not ok:
            continue
        made, cue_path, target_path, overrides = table.simulate_shots(
            cue_ball, target_ball, pocket, return_paths=True
        )
        out = f"feas_shot_{idx}_{'made' if made else 'miss'}.png"
        table.render_with_paths(cue_path, target_path, pocket=pocket, out_path=out, overrides=overrides)
        print("Saved:", out)
        idx += 1

if __name__ == "__main__":
    run()
