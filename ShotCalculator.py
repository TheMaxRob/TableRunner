import copy
from Table import Table, Ball, BallType  
import math
from typing import Literal, overload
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

            if ctDist < 2.2 * BALL_R or tpDist < 2.2 * BALL_R:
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

        # Distances - floor in case they somehow get to 0 and mess up multiplication
        cue_to_target = max(0.01, math.dist(cue_ball.location, target_ball.location))
        target_to_pocket = max(0.01, math.dist(target_ball.location, pocket))

        # Difficulty is a function of distance and angle. This is to say,
        # a short shot with 80+ degree cut isn't all that bad, but a long
        # shot across the table with a 60 degree cut is very hard
        distance_difficulty = cue_to_target + (target_to_pocket * 0.5)
        cut = self.calculate_cut(cue_ball, target_ball, pocket) / 10 # so the cut isn't weighted so heavily

        return distance_difficulty * cut

    # def simulate_feasible_shots(self, table_state=None):
    #     table_state = table_state or self.table
    #     feasible_shots = self.determine_feasible_shots(table_state)
    #     shot_difficulties = {}
    #     for shot in feasible_shots:
    #         cue_ball, target_ball, pocket = shot
    #         difficulty = self.determine_shot_difficulty(cue_ball, target_ball, pocket)
    #         shot_difficulties[shot] = difficulty
    #     return shot_difficulties
    
    # These overrides are because this can sometimes return different responses
    @overload
    def simulate_shot(
        self,
        cue_ball: Ball,
        target_ball: Ball,
        pocket,
        power: float,
        return_paths: Literal[True],
        table_state=None,
        is_final_path=False
    ) -> tuple[bool, list, list, dict, bool]: ...

    @overload
    def simulate_shot(
        self,
        cue_ball: Ball,
        target_ball: Ball,
        pocket,
        power: float,
        return_paths: Literal[False] = False,
        table_state=None,
        is_final_path=False
    ) -> tuple[bool, bool]: ...

    def simulate_shot(
        self,
        cue_ball: Ball,
        target_ball: Ball,
        pocket,
        power: float,
        return_paths: bool = False,
        table_state=None,
        is_final_path=False
    ) -> tuple[bool, list, list, dict, bool] | tuple[bool, bool]:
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
        fall_radius = ball_radius * 1.35

        world_balls = []

        for ball in table_state.balls:
            if ball is None:
                world_balls.append(None)
            else:
                new_ball, shape = create_ball(ball.location, f"ball_{ball.number}", (255, 0, 0, 255))
                world_balls.append((new_ball, shape))

        world_cue = world_balls[0][0]
        world_target = world_balls[target_ball.number][0]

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

        # Convert to Pymunk Vec2d
        direction = pm.Vec2d(float(aim_vector[0]), float(aim_vector[1]))
        world_cue.velocity = direction * cue_power_mps

        if is_final_path: 
            print("Cue start:", world_cue.position, "Target:", world_target.position)
            print("Aim Vector:", aim_vector)
            print("Direction:", direction)
            # debug shot visualization
            draw_shot(world_cue.position, world_target.position, pocket, contact_point, aim_vector)
        

        # Step simulation
        cue_path, target_path = [], []
        target_ball_in_motion = False
        cue_combo = False
        target_combo = False
        is_combo_shot = False
        target_ball_name = f"ball_{target_ball.number}"
        for _ in range(900):
            space.step(1 / 120)
            cue_path.append((world_cue.position.x, world_cue.position.y))
            target_path.append((world_target.position.x, world_target.position.y))

            tx, ty = world_target.position.x, world_target.position.y
            cx, cy = world_cue.position.x, world_cue.position.y

            pocketed = False
            for pocket in pockets:
                catch_cue_px, catch_cue_py = pocket_center_inset(pocket, table_w, table_h, 0.05, ball_radius)
                if math.hypot(catch_cue_px - cx, catch_cue_py - cy) < fall_radius: pocketed = True
            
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
                        overrides[i] = (world_balls[i][0].position.x, world_balls[i][0].position.y)
                if return_paths:
                    return True, cue_path, target_path, overrides, is_combo_shot
                return True, is_combo_shot

            # If no balls are rolling, end simulation.
            # If any ball other than the cue or target is rolling AND
            # target is rolling, that means we have hit target but 
            noMotion = True
            for world_ball in world_balls:
                if not world_ball: continue
                ball, shape = world_ball
                if ball.kinetic_energy != 0: noMotion = False
                # If this is the target ball, check whether it has started moving
                if shape.userData == target_ball_name and ball.kinetic_energy != 0 and not target_ball_in_motion: 
                    print("target_ball_in_motion: True!")
                    target_ball_in_motion = True

                # If not, if this ball is in motion and the target is already in motion, this is a combo shot. We will return this
                # so the difficulty measure can account for this difficulty spike.
                # This actually doesn't help though unless we know WHICH ball hit this ball between the cue and the target. Becuase
                # if the cue hits another ball AFTER hitting the target, we don't actually care

                # Difficulty increase if the target hits another ball OR the cue hits another ball BEFORE hitting the target.
                # so if target_ball_in_motion = False, and another ball starts rolling, difficulty spike.
                # if target_ball_in_motion = True, we need to check whether the cue or target is closer, which tells us which ball
                # struck this ball. Then we can add it to a bank of already-checked balls. This isn't perfectly robust because of 
                # a case where the cue ball hits the extra ball and then the target hits it afterwards, but that would be very rare.
                if ( ball.kinetic_energy != 0 
                    and shape.userData != target_ball_name 
                    and shape.userData != "ball_0"
                ):
                    if target_ball_in_motion == False and not cue_combo:
                        print("cue hit another ball, combo shot detected!")
                        is_combo_shot = True
                        cue_combo = True
                    else:
                        # target has already been hit - is the cue or target closer?
                        cue_dist = math.dist(world_cue.position, ball.position)
                        target_dist = math.dist(world_target.position, ball.position)
                        # if target is closer, this is a combo shot!
                        if (cue_dist >= target_dist and not target_combo):
                            print("target hit another ball, combo shot detected!")
                            target_combo = True
                            is_combo_shot = True
            if noMotion: break


        # If we get this far, the shot has missed (this is rare but can happen)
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
                overrides[i] = (world_balls[i][0].position.x, world_balls[i][0].position.y)

        if return_paths:
            #print("Cue Final Position:", cue.position)
            #print("Target Final Position:", target.position)
            return False, cue_path, target_path, overrides, is_combo_shot

        #print("Cue Final Position:", cue.position)
        #print("Target Final Position:", target.position)
        return False, is_combo_shot

    # Will implement spin options for each shot
    def simulate_spins(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
        pass


    def dfs(self, table_state=None, cumulative_difficulty: float = 0.0, path=None):
        table_state = table_state or self.table
        path = path or []

        feasible_shots = self.determine_feasible_shots(table_state=table_state)
        if not feasible_shots:
            remaining = len([b for b in table_state.balls if b and (b.classification == table_state.shooter or b.classification == BallType.EIGHT)]) * 100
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

                made, cue_path, target_path, overrides, is_combo_shot = self.simulate_shot(
                    cue_ball_child,
                    target_ball_child,
                    pocket,
                    power,
                    return_paths=True,
                    table_state=child,
                # ) # type: ignore
                )
                if not made:
                    continue

                self.apply_overrides_in_place(child, overrides=overrides)
                # We need to account for difficulty spikes other than simple distance + angle.
                # Ex. DFS figured out it could bank the target ball off another ball with extreme
                # precision but soft angle to turn an impossible shot into an 'easy' shot.

                # Something like a 'precision' metric, like how tight of a window do you actually have 
                # to make this shot go in. But I think that would require simulating different angles
                # to see whether they work or not, such as in the above case. Tough problem.

                # One simple solution for now could be to just check whether any other balls were touched
                # by the cue or the target ball during the shot, which is a big difficulty spike.

                # There's an interesting balance to be had regarding running the table. Our dfs optimizes for a one-turn run,
                # but in some cases that would require a series of barely possible shots all in a row, whereas there may
                # have been a simple route that cleared all but one ball, which is surely a better recommendation. I'm not sure
                # how exactly to handle this programatically other than just fine-tuning the penalty for a ball left on the table.

                # Penalty for: cue ball moves a ball BEFORE hitting the target, or target moves any ball at any time.

                shot_difficulty = self.determine_shot_difficulty(cue_ball_child, target_ball_child, pocket, table_state=table_state)
                if is_combo_shot: shot_difficulty *= 3 # I made up this hard-coded multiplier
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

- Precisely banking off other balls for combination shots is NOT EASY!
"""