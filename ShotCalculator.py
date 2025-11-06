# game.py
import copy
from Table import Table, Ball, BallType  
import math
from CollisionListener import AlwaysBounceListener
from Box2D import (
    b2World, b2Vec2, b2CircleShape, b2PolygonShape, b2BodyDef, b2FixtureDef, 
)
import numpy as np

class ShotCalculator:
    def __init__(self, table: Table):
        self.table = table
        self.current_state = table # Might use for mutable table to denote current state
    
    def shot_is_feasible(self, cue_ball: Ball, target_ball: Ball, pocket: tuple, table_state=None):
        print(f"Pocket at {pocket}")
        table_state = table_state or self.table
        
        cue_target = math.dist(cue_ball.location, target_ball.location)
        target_pocket = math.dist(target_ball.location, pocket)
        
        cut_deg = self.calculate_cut(cue_ball, target_ball, pocket)

        # Tunable constants
        BALL_R = 0.028575
        POCKET_CATCH = 0.060

        # Max-cut baseline and distance penalties (degrees per meter)
        A_BASE = 85.0            # up-close max cut
        B_CUE = 25.0             # penalty per meter of cue->target
        C_POCKET = 20.0          # penalty per meter of target->pocket
        MIN_CUT = 15.0           # don't allow heroic 80° shot from across the table
        MAX_CUT = 85.0           # Hard limit for reasonable cut even up close

        # Player aim tolerance (better aim when close)
        AIM_TOLERANCE_MAX = 10.0
        AIM_TOLERANCE_MIN = 3.0
        AIM_TOLERANCE_SLOPE = 6.0
    
        max_cut_degrees = A_BASE - B_CUE * cue_target - C_POCKET * target_pocket
        max_cut_degrees = max(MIN_CUT, min(MAX_CUT, max_cut_degrees))

        # If cut is simply too extreme we can reject on the spot
        if cut_deg > max_cut_degrees: 
            return False
        
        tp = max(0.05, target_pocket)
        required_window_degree = math.degrees(math.atan(POCKET_CATCH / tp))

        aim_tol_degree = AIM_TOLERANCE_MAX - AIM_TOLERANCE_SLOPE * cue_target
        aim_tol_degree = max(AIM_TOLERANCE_MIN, min(AIM_TOLERANCE_MAX, aim_tol_degree))
        if required_window_degree < aim_tol_degree:
            return False
        
        # NOTE: It's very rare for a ball to have a feasible shot on two pockets. It only really happens between two 
        # corner pockets when the cue ball is near the vertical middle of the board. This is an improvement I could look at:
        # if you find a feasible shot, you're very unlikely to find another feasible shot on that ball and can cut short?
        
        # Find if path is clear
        # This could also benefit from some kind of distance tolerance scaling - will come back
        for ball in table_state.balls:
            if ball is None:
                continue
            if ball == cue_ball or ball == target_ball:
                continue

            # Draw a line between the cue ball and target ball at the specific angle required to make the shot
            ctLine = (cue_ball.location, target_ball.location)
            tpLine = (target_ball.location, pocket)
            # If any ball is within a very small distance of these lines, path is blocked
            ctDist = self.point_to_line_distance(ball.location, ctLine[0], ctLine[1])
            tpDist = self.point_to_line_distance(ball.location, tpLine[0], tpLine[1])
            if ctDist < 1.075 * BALL_R or tpDist < 1.075 * BALL_R:
                return False

        return True

    def point_to_line_distance(self, point, line_start, line_end):
        px, py = point
        x1, y1 = line_start
        x2, y2 = line_end

        # Line segment length squared
        line_len_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
        if line_len_sq == 0:
            return math.dist(point, line_start)  # line_start == line_end

        # Project point onto the line segment, finding the parameterized position t
        t = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / line_len_sq
        t = max(0, min(1, t)) 

        # Find the closest point on the segment
        closest_x = x1 + t * (x2 - x1)
        closest_y = y1 + t * (y2 - y1)

        return math.dist(point, (closest_x, closest_y))

    # Find angle from which cue ball must hit target ball to send it to the pocket
    def angle_between(self, p1, p2):
        return math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    
    def calculate_cut(self, cue_ball, target_ball, pocket):
        angle_ct = self.angle_between(cue_ball.location, target_ball.location)
        angle_tp = self.angle_between(target_ball.location, pocket)

        cut = abs((angle_tp - angle_ct + math.pi) % (2*math.pi) - math.pi)
        cut_deg = math.degrees(cut)
        return cut_deg

    def determine_feasible_shots(self, table_state=None):
        table_state = table_state or self.table
        feasible_shots = []
        cue_ball = next((b for b in table_state.balls if b.classification == BallType.CUE), None)
        
        if cue_ball:
            for ball in table_state.balls:
                if ball is not None:
                    if ball.classification == table_state.shooter:
                        # Placeholder pocket positions (x, y)
                        print("checking ball:", ball.number)
                        pockets = [(0, 0), (1.42, 1.42), (1.42, 0), (2.84, 0), (0, 1.42), (2.84, 1.42)]
                        for pocket in pockets:
                            if self.shot_is_feasible(cue_ball, ball, pocket, table_state=table_state):
                                print("feasible shot found")
                                feasible_shots.append((cue_ball, ball, pocket))
        return feasible_shots

    def determine_shot_difficulty(self, cue_ball: Ball, target_ball: Ball, pocket: tuple, table_state=None):
        """
        Compute difficulty based on:
        - distance between cue_ball and target_ball
        - alignment to pocket
        - future position handling
        """
        import math

        # Distances
        cue_to_target = math.dist(cue_ball.location, target_ball.location)
        target_to_pocket = math.dist(target_ball.location, pocket)

        # Heuristic difficulty score (smaller is easier)
        # Extremely basic difficulty calculation for now for proof of concept
        difficulty = cue_to_target + (target_to_pocket * 0.75)
        return difficulty

    def simulate_feasible_shots(self, table_state=None):
        table_state = table_state or self.table
        feasible_shots = self.determine_feasible_shots(table_state)
        shot_difficulties = {}
        for shot in feasible_shots:
            cue_ball, target_ball, pocket = shot
            difficulty = self.determine_shot_difficulty(cue_ball, target_ball, pocket)
            shot_difficulties[shot] = difficulty
        return shot_difficulties
    
    def simulate_shot(self, cue_ball: Ball, target_ball: Ball, pocket, return_paths=False, table_state=None):
        table_state = table_state or self.table
        # --- local physical constants ---
        wall_thickness = 0.05
        ball_radius    = 0.028575
        pocket_radius  = 0.060
        cue_power_mps  = 1.0
        dt             = 1.0 / 120.0
        steps          = 3000

        
        # --- build world + listener ---
        world = b2World(gravity=(0, 0), doSleep=True)
        listener = AlwaysBounceListener()
        world.contactListener = listener

        table_w, table_h = table_state.width, table_state.height

        # --- rails ---
        def add_wall(x, y, w, h, label):
            shape = b2PolygonShape(box=(w * 0.5, h * 0.5))

            # Define fixture with high restitution and low threshold
            fixture_def = b2FixtureDef(
                shape=shape,
                density=0.0,                 # static
                friction=0.0,                # no tangential drag
                restitution=0.95,            # strong bounce
            )

            body = world.CreateStaticBody(position=(x, y), fixtures=fixture_def)
            body.userData = label
            return body


        # Create 4 walls
        add_wall(table_w * 0.5, 0.0,        table_w, wall_thickness, "rail_bottom")
        add_wall(table_w * 0.5, table_h,    table_w, wall_thickness, "rail_top")
        add_wall(0.0,           table_h*0.5, wall_thickness, table_h, "rail_left")
        add_wall(table_w,       table_h*0.5, wall_thickness, table_h, "rail_right")


        # --- pocket capture geometry (inset inside the rails) ---
        def _catch_center_for_corner(pocket_xy):
            px, py = pocket_xy
            inset = wall_thickness * 0.5 + ball_radius * 0.8  # inside rail, near mouth
            cx = inset if px <= 0.0 else (table_w - inset)
            cy = inset if py <= 0.0 else (table_h - inset)
            return cx, cy

        catch_px, catch_py = _catch_center_for_corner(pocket)
        capture_r = ball_radius * 1.35  # generous "fall" radius; tune as needed


        # --- balls ---
        def create_ball(x, y, label):
            body_def = b2BodyDef()
            body_def.type = 2
            body_def.position = (x, y)

            body = world.CreateBody(body_def)

            shape = b2CircleShape(radius=ball_radius)

            # Define fixture with slight friction, high restitution
            fixture_def = b2FixtureDef(
                shape=shape,
                density=1.0,
                friction=0.02,
                restitution=0.95,
            )

            body.CreateFixture(fixture_def)
            body.userData = label
            body.linearDamping  = 0.05
            body.angularDamping = 0.05

            return body


        cue    = create_ball(*cue_ball.location,    label="cue")
        target = create_ball(*target_ball.location, label="target")
        
        # Create rest of board state balls
        # NOTE: This is very expensive, might need to find a better way (not sure there is one)
        for ball in table_state.balls:
            if ball is None: continue
            if ball.number in (cue_ball.number, target_ball.number):
                continue

            create_ball(*ball.location, label=ball.number)

        # Calculate contact point
        # 1. Draw line between pocket and ball
        # 2. Extend line by radius of ball
        # 3. End of line should be contact point
        
        # Extend line from target_ball by radius
        to_pocket = np.array(pocket) - np.array(target_ball.location)

        # Step 2: normalize and extend *backward* by one radius (to find where cue should contact target)
        to_pocket /= np.linalg.norm(to_pocket)
        contact_point = np.array(target_ball.location) - to_pocket * ball_radius*2
        print("Computed Contact Point:", contact_point)


        # Step 3: aim vector from cue ball to this contact point
        aim_vector = contact_point - np.array(cue_ball.location)
        aim_vector /= np.linalg.norm(aim_vector)

        print("Aim Vector:", aim_vector)

        # Step 4: apply that to cue's velocity
        direction = b2Vec2(float(aim_vector[0]), float(aim_vector[1]))
        print("Direction:", direction)
        cue.linearVelocity = direction * cue_power_mps

        cue_path, target_path = [], []

        for _ in range(steps):
            world.Step(dt, 10, 10)
            world.ClearForces()

            cue_path.append((cue.position.x, cue.position.y))
            target_path.append((target.position.x, target.position.y))

            # pocket check for target
            tx, ty = target.position.x, target.position.y
            if math.hypot(catch_px - tx, catch_py - ty) < capture_r:
                print("shot made")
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
        print("miss")
        overrides = {
            cue_ball.number: (cue.position.x, cue.position.y),
            target_ball.number: (target.position.x, target.position.y)
        }
        if return_paths:
            print("Cue Final Position:", cue.position)
            print("Target Final Position:", target.position)
            return False, cue_path, target_path, overrides
        print("Cue Final Position:", cue.position)
        print("Target Final Position:", target.position)
        return False

    # Will implement several spin options for each shot
    def simulate_spins(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
        pass


    def dfs(self, table_state=None, cumulative_difficulty=0, path=None):
        table_state = table_state or self.table
        path = path or []

        feasible_shots = self.determine_feasible_shots(table_state=table_state)
        if not feasible_shots:
            remaining = len([b for b in table_state.balls if b and b.classification == table_state.shooter])
            print("no feasible shots found")
            return cumulative_difficulty + remaining, path

        print("feasible shots:", feasible_shots)
        best_score = float("inf")
        best_path = path

        for cue_ball, target_ball, pocket in feasible_shots:
            child = copy.deepcopy(table_state)

            # Rebind balls to the child state by number
            cue_ball_child = next(b for b in child.balls if b and b.classification == BallType.CUE)
            target_ball_child = child.balls[target_ball.number] if target_ball else None
            if target_ball_child is None:
                continue

            made, cue_path, target_path, overrides = self.simulate_shot(
                cue_ball_child, target_ball_child, pocket,
                return_paths=True, table_state=child
            )
            if not made:
                continue

            self.apply_overrides_in_place(child, overrides=overrides)

            shot_difficulty = self.determine_shot_difficulty(cue_ball_child, target_ball_child, pocket, table_state=table_state)
            new_path = path + [(cue_ball_child, target_ball_child, pocket)]

            total_difficulty, result_path = self.dfs(
                child,
                cumulative_difficulty + shot_difficulty,
                new_path,
            )

            if total_difficulty < best_score:
                best_score = total_difficulty
                best_path = result_path

        return best_score, best_path

    def apply_overrides_in_place(self, table: Table, overrides: dict[int, tuple[float,float] | None]):
        """
        This one actually deserves an explanation
        Mutates the input table according to the given overrides from simulate_shot:
        - overrides: 
            - pos tuple => move ball to pos
            - None      => this ball was pocked, remove from table
        Mutates  according to overrides from simulate_shots:
        - pos tuple => move that ball to pos
        - None      => pocketed; remove from table
        """
        for num, pos in (overrides).items():
            # Ensure list long enough and slot exists
            if num < 0 or num >= len(table.balls):
                continue
            if pos is None:
                table.balls[num] = None
            else:
                if table.balls[num] is None:
                    # If the slot got None (somehow), skip 
                    continue
                table.balls[num].location = pos

    def run_table(self):
        return self.dfs(self.table)
    
"""
TODO:
GAME LOGIC:
- Implement actual feasibility logic in determine_shot_is_feasible
    - Need to change from angle simulation to path between ball and pocket
- Flesh out difficulty calculation in determine_shot_difficulty
- Expand simulate_shot to handle more complexities: 
    - Collision with other balls (currently only works for cue and target ball)
    - Spin
    - How to prune this decision tree? Currently we are exploring a huge number of possibilities. 
        - feasibility check will help here, but engine to decide which shots might be out of scope. Will look into it.
    - Account for different power levels of shots, where the ball might fan out in different ways.
        - This increases complexity a ton, discrete power levels probably.
    - Discard shots that pocket the cue ball
    - Keep a world simulation in the Table object so we can simulate all balls, not just cue and target

- AI that will suggest optimal shot based on current table state. Would be interesting to have like an overlay:
    - AI overlays the path to shoot the cue ball to hit the target ball and where it wants the cue ball to leave after the shot.
- WALL BOUNCES: transpose cue ball to account for potential bank shots?


COMPUTER VISION:
- Get a real table state from a real image of a table
    - OpenCV can probably help with ball detection & classification, but might be interesting to do it myself.
        - Edge detection for stripe ball detection, can also check for number if possible
    - Determine ball locations via image processing
    - Distinguishing cue ball? Probably needs a separate check for white color detection or something.
    - How to determine table boundaries from a picture that might have perspective distortion? 
        - Have to do some kind of perspective transform to get a top-down view or something.

        

"""