# game.py
import copy
from Table import Table, Ball, BallType  
import math
import numpy as np
import pymunk as pm
from pymunk import Vec2d
from plotting import draw_shot, draw_table_state

pockets = [(0, 0), (1.42, 1.42), (1.42, 0), (2.84, 0), (0, 1.42), (2.84, 1.42)]

class ShotCalculator:
    def __init__(self, table: Table):
        self.table = table
        self.current_state = table # Might use for mutable table to denote current state
    
    def shot_is_feasible(self, cue_ball: Ball, target_ball: Ball, pocket: tuple, table_state=None):
        table_state = table_state or self.table
        
        cue_target = math.dist(cue_ball.location, target_ball.location)
        target_pocket = math.dist(target_ball.location, pocket)
        
        cut_deg = self.calculate_cut(cue_ball, target_ball, pocket)
        
        BALL_R = 0.028575
        POCKET_CATCH = 0.060

        # Max-cut baseline and distance penalties (degrees per meter)
        A_BASE = 85.0            # up-close max cut
        B_CUE = 10.0             # penalty per meter of cue->target
        C_POCKET = 20.0          # penalty per meter of target->pocket
        MIN_CUT = 15.0           # don't allow heroic 80° shot from across the table
        MAX_CUT = 85.0           # Hard limit for reasonable cut even up close

        # Player aim tolerance (better aim when close)
        # This definitely needs some reworking
        AIM_TOLERANCE_MAX = 15.0
        AIM_TOLERANCE_MIN = 1.5
        AIM_TOLERANCE_SLOPE = 1.0
    
        max_cut_degrees = A_BASE - B_CUE * cue_target - C_POCKET * target_pocket
        max_cut_degrees = max(MIN_CUT, min(MAX_CUT, max_cut_degrees))

        # If cut is simply too extreme we can reject on the spot
        if cut_deg > max_cut_degrees: 
            return False
        
        tp = max(0.05, target_pocket)
        required_window_degree = 2.0 + 6.0 * (tp / (tp + 0.5))

        aim_tol_degree = AIM_TOLERANCE_MAX - AIM_TOLERANCE_SLOPE * cue_target
        aim_tol_degree = max(AIM_TOLERANCE_MIN, min(AIM_TOLERANCE_MAX, aim_tol_degree))
        if required_window_degree > aim_tol_degree:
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

            if ctDist < 2.1 * BALL_R or tpDist < 2.1 * BALL_R:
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
    def angle_between_segments(self, p1_start, p1_end, p2_start, p2_end):
        v1x = p1_end[0] - p1_start[0]
        v1y = p1_end[1] - p1_start[1]
        v2x = p2_end[0] - p2_start[0]
        v2y = p2_end[1] - p2_start[1]

        len1 = math.hypot(v1x, v1y)
        len2 = math.hypot(v2x, v2y)
        if len1 == 0 or len2 == 0:
            return 0.0  
        
        v1x /= len1
        v1y /= len1
        v2x /= len2
        v2y /= len2

        dot = v1x * v2x + v1y * v2y
        dot = max(-1.0, min(1.0, dot))

        angle_rad = math.acos(dot)
        return math.degrees(angle_rad)
    
    def calculate_cut(self, cue_ball, target_ball, pocket):
        cut = self.angle_between_segments(cue_ball.location, target_ball.location, target_ball.location, pocket)
        return cut


    def determine_feasible_shots(self, table_state=None):
        table_state = table_state or self.table
        feasible_shots = []
        cue_ball = next((b for b in table_state.balls if b.classification == BallType.CUE), None)
        solids_left = sum(1 for b in table_state.balls if b and b.classification == BallType.SOLID)
        stripes_left = sum(1 for b in table_state.balls if b and b.classification == BallType.STRIPE)
        can_shoot_eight = (
            (table_state.shooter == BallType.SOLID and solids_left == 0) or
            (table_state.shooter == BallType.STRIPE and stripes_left == 0)
        )

        if cue_ball:
            for ball in table_state.balls:
                if ball is not None:
                    if ball.classification == BallType.CUE:
                        continue

                    
                    if ball.classification == table_state.shooter or (ball.classification == BallType.EIGHT and can_shoot_eight):
                        #print("checking ball:", ball.number)
                        for pocket in pockets:
                            if self.shot_is_feasible(cue_ball, ball, pocket, table_state=table_state):
                                #print("feasible shot found")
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
    
    def simulate_shot(self, cue_ball: Ball, target_ball: Ball, pocket, power, return_paths=False, table_state=None, ):
        table_state = table_state or self.table
        space = pm.Space()
        space.gravity = (0, 0)
        space.damping = 0.98

        # Physical constants
        table_w, table_h = table_state.width, table_state.height
        ball_radius = 0.028575
        ball_mass = 0.17
        cue_power_mps = power

        static = space.static_body

        # Walls/Rails
        walls = [
            pm.Segment(static, (0, 0), (table_w, 0), 0.02),
            pm.Segment(static, (0, table_h), (table_w, table_h), 0.02),
            pm.Segment(static, (0, 0), (0, table_h), 0.02),
            pm.Segment(static, (table_w, 0), (table_w, table_h), 0.02)
        ]

        for w in walls:
            w.elasticity = 0.95
            w.friction = 0.05
        space.add(*walls)

        def create_ball(position, label, color):
            moment = pm.moment_for_circle(ball_mass, 0, ball_radius)
            body = pm.Body(ball_mass, moment)
            body.position = position
            shape = pm.Circle(body, ball_radius)
            shape.elasticity = 0.95
            shape.friction = 0.2
            shape.color = color
            shape.userData = label
            space.add(body, shape)
            return body, shape

        def is_in_side_pocket(x, y, table_w, table_h):
            opening = 0.14
            depth = 0.04

            mid = table_w / 2

            # bottom side pocket
            if abs(x - mid) < opening/2 and y < depth:
                return True

            # top side pocket
            if abs(x - mid) < opening/2 and y > table_h - depth:
                return True

            return False

        def is_in_corner_pocket(x, y, table_w, table_h):
            opening = 0.12   # ~12 cm total opening
            depth = 0.06

            pockets = {
                "BL": (0, 0),
                "BR": (table_w, 0),
                "TL": (0, table_h),
                "TR": (table_w, table_h),
            }

            # bottom-left
            if x < opening and y < depth:
                return True

            # bottom-right
            if x > table_w - opening and y < depth:
                return True

            # top-left
            if x < opening and y > table_h - depth:
                return True

            # top-right
            if x > table_w - opening and y > table_h - depth:
                return True

            return False

        def is_pocketed(x, y, table_w, table_h):
            return (
                is_in_corner_pocket(x, y, table_w, table_h) or
                is_in_side_pocket(x, y, table_w, table_h)
            )

        # Compute pocket center inset (for fall detection)
        def pocket_center_inset(pocket_xy, table_w, table_h, wall_thickness, ball_radius):
            px, py = pocket_xy
            inset = wall_thickness * 0.5 + ball_radius * 0.8
            cx, cy = px, py
            if abs(px - 0.0) < 1e-6:
                cx = inset
            elif abs(px - table_w) < 1e-6:
                cx = table_w - inset
            if abs(py - 0.0) < 1e-6:
                cy = inset
            elif abs(py - table_h) < 1e-6:
                cy = table_h - inset
            return (cx, cy)

        catch_px, catch_py = pocket_center_inset(pocket, table_w, table_h, 0.05, ball_radius)
        fall_radius = ball_radius * 1.2

        world_balls = []

        for ball in table_state.balls:
            if ball is None:
                world_balls.append(None)
            else:
                new_ball, _ = create_ball(ball.location, f"ball_{ball.number}", (255, 0, 0, 255))
                world_balls.append(new_ball)

        cue = world_balls[0]
        target = world_balls[target_ball.number]

        # Aiming Geometry
        to_pocket = np.array(pocket) - np.array(target_ball.location)
        to_pocket /= np.linalg.norm(to_pocket)
        # Compute direction from target → pocket
        dir_tp = (
            (pocket[0] - target_ball.location[0]),
            (pocket[1] - target_ball.location[1])
        )
        mag_tp = math.hypot(*dir_tp)
        dir_tp = (dir_tp[0] / mag_tp, dir_tp[1] / mag_tp)

        # Dynamic constants to tune for angle corruption
        k_angle = 0.25
        k_speed = 0.05
        v = cue_power_mps

        # Compare center-based and contact-based cut angles
        cut_angle = self.calculate_cut(cue_ball, target_ball, pocket)

        # Compute contact offset factor (usually between 1.7 and 2.0)
        # This is necessary because angles are (seemingly) incorrectly
        # calculated by the simulator world - the longer the shot, the 
        # more inaccurate. This makes sense from a player perspective
        # but is not how we want the bot to behave, so this (very hacky)
        # solution manually tunes angles of longer shots.
        contact_factor = 2.0 - k_angle * math.sin(cut_angle) - k_speed * v
        contact_factor = max(1.7, min(2.0, contact_factor))

        
        contact_point = np.array(target_ball.location) - to_pocket * (ball_radius*contact_factor)

        cut_contact = self.angle_between_segments(
            cue_ball.location,
            contact_point,
            target_ball.location,
            pocket
        )

        # Debugging checks for cut offsets
        # print(f"Cut (center-based): {cut_angle:.3f}° | Cut (contact-based): {cut_contact:.3f}°")

        # Physically correct contact point (1× radius offset)
        # print(f"Cut Angle: {math.degrees(cut_angle):.2f}° | Speed: {v:.2f} m/s | "
        # f"Contact Factor: {contact_factor:.3f} | Offset: {ball_radius*contact_factor:.4f} m")
        # print(f"Computed Contact Point: {contact_point}")

        # Aim vector from cue → contact
        aim_vector = contact_point - np.array(cue_ball.location)
        aim_vector /= np.linalg.norm(aim_vector)
        #print("Aim Vector:", aim_vector)

        # Convert to Pymunk Vec2d
        direction = pm.Vec2d(float(aim_vector[0]), float(aim_vector[1]))
        #print("Direction:", direction)
        #print("Cue start:", cue.position, "Target:", target.position)

        cue.velocity = direction * cue_power_mps

        # Debug shot visualization
        #draw_shot(cue.position, target.position, pocket, contact_point, aim_vector)

        # Step simulation
        cue_path, target_path = [], []

        for _ in range(900):
            space.step(1 / 120)
            cue_path.append((cue.position.x, cue.position.y))
            target_path.append((target.position.x, target.position.y))

            tx, ty = target.position.x, target.position.y
            cx, cy = cue.position.x, cue.position.y

            pocketed = False
            for pocket in pockets:
                if is_pocketed(tx, ty, table_w, table_h):
                    pocketed = True

            
            if pocketed: break

            if math.hypot(catch_px - tx, catch_py - ty) < fall_radius:
                #print("✅ shot made")
                # draw_table_state(
                #     table_state=table_state,
                #     world_balls=world_balls,
                #     cue_path=cue_path,
                #     target_path=target_path,
                #     pocket=pocket,
                #     out_path=f"shot_visual_{target_ball.number}.png",
                #     title=f"After Shot on #{target_ball.number}"
                # )
                overrides = {}
                for i in range(len(table_state.balls)):
                    if table_state.balls[i] is None or table_state.balls[i].number == target_ball.number:
                        overrides[i] = None
                    else:
                        overrides[i] = (world_balls[i].position.x, world_balls[i].position.y)
                if return_paths:
                    return True, cue_path, target_path, overrides
                return True

            if cue.kinetic_energy == 0 and target.kinetic_energy == 0:
                break

        #print("❌miss")
        # draw_table_state(
        #     table_state=table_state,
        #     world_balls=world_balls,
        #     cue_path=cue_path,
        #     target_path=target_path,
        #     pocket=pocket,
        #     out_path=f"shot_visual_{target_ball.number}.png",
        #     title=f"After Shot on #{target_ball.number}"
        # )

        # Throw the new ball positions forward to the next table_state
        overrides = {}
        for i in range(len(table_state.balls)):
            if table_state.balls[i] is None:
                overrides[i] = None
            else:
                overrides[i] = (world_balls[i].position.x, world_balls[i].position.y)

        if return_paths:
            #print("Cue Final Position:", cue.position)
            #print("Target Final Position:", target.position)
            return False, cue_path, target_path, overrides

        #print("Cue Final Position:", cue.position)
        #print("Target Final Position:", target.position)
        return False

    # Will implement spin options for each shot
    def simulate_spins(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
        pass


    def dfs(self, table_state=None, cumulative_difficulty=0, path=None):
        table_state = table_state or self.table
        path = path or []

        feasible_shots = self.determine_feasible_shots(table_state=table_state)
        if not feasible_shots:
            remaining = len([b for b in table_state.balls if b and (b.classification == table_state.shooter or b.classification == BallType.EIGHT)]) * 10
            #print("no feasible shots found")
            #print("remaining balls:", remaining/10)
            return cumulative_difficulty + remaining, path

        #print("feasible shots:", feasible_shots)
        best_score = float("inf")
        best_path = path

        mps_options = [0.5, 1.0, 1.5]

        for cue_ball, target_ball, pocket in feasible_shots:
            for power in mps_options:
                child = copy.deepcopy(table_state)

                # Rebind balls to the child state by number
                cue_ball_child = next(b for b in child.balls if b and b.classification == BallType.CUE)
                target_ball_child = child.balls[target_ball.number] if target_ball else None
                if target_ball_child is None:
                    continue

                made, cue_path, target_path, overrides = self.simulate_shot(
                    cue_ball_child, target_ball_child, pocket,
                    return_paths=True, table_state=child, power=power
                )
                if not made:
                    continue

                self.apply_overrides_in_place(child, overrides=overrides)

                shot_difficulty = self.determine_shot_difficulty(cue_ball_child, target_ball_child, pocket, table_state=table_state)
                new_path = path + [(cue_ball_child, target_ball_child, pocket, power)]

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
            - None      => this ball was pocketed, remove from table
        """
        for num, pos in (overrides).items():
            if num < 0 or num >= len(table.balls):
                continue
            if pos is None:
                table.balls[num] = None
            else:
                if table.balls[num] is None:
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
- Globalize constant variables like ball_radius?

COMPUTER VISION:
- Get a real table state from a real image of a table
    - OpenCV can probably help with ball detection & classification, but might be interesting to do it myself.
        - Edge detection for stripe ball detection, can also check for number if possible
    - Determine ball locations via image processing
    - Distinguishing cue ball? Probably needs a separate check for white color detection or something.
    - How to determine table boundaries from a picture that might have perspective distortion? 
        - Have to do some kind of perspective transform to get a top-down view or something.

        

"""