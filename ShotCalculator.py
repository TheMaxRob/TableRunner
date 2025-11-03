# game.py
import copy
from Table import Table, Ball, BallType  
import math

class ShotCalculator:
    def __init__(self, table: Table):
        self.table = table
    
    def shot_is_feasible(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
        # Find angle from which cue ball must hit target ball to send it to the pocket
        def angle_between(p1, p2):
            return math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        
        cue_target = math.dist(cue_ball.location, target_ball.location)
        target_pocket = math.dist(target_ball.location, pocket)
        angle_ct = angle_between(cue_ball.location, target_ball.location)
        angle_tp = angle_between(target_ball.location, pocket)

        cut = abs((angle_tp - angle_ct + math.pi) % (2*math.pi) - math.pi)
        cut_deg = math.degrees(cut)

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
        required_degree = required_window_degree
        if required_window_degree < aim_tol_degree:
            return False
        
        # NOTE: It's very rare for a ball to have a feasible shot on two pockets. It only really happens between two 
        # corner pockets when the cue ball is near the vertical middle of the board. This is an improvement I could look at:
        # if you find a feasible shot, you're very unlikely to find another feasible shot on that ball and can cut short?
        
        # Find if path is clear
        # This could also benefit from some kind of distance tolerance scaling - will come back
        for ball in self.table.balls:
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

    def determine_feasible_shots(self, table_state: Table):
        feasible_shots = []
        cue_ball = next((b for b in table_state.balls if b.classification == BallType.CUE), None)
        
        if cue_ball:
            for ball in table_state.balls:
                if ball.classification == table_state.shooter:
                    # Placeholder pocket positions (x, y)
                    print("checking ball:", ball)
                    pockets = [(0, 0), (2.84, 0), (0, 1.42), (2.84, 1.42)]
                    for pocket in pockets:
                        if self.shot_is_feasible(cue_ball, ball, pocket):
                            feasible_shots.append((cue_ball, ball, pocket))
        return feasible_shots

    def determine_shot_difficulty(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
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

    def simulate_feasible_shots(self, table_state: Table):
        feasible_shots = self.determine_feasible_shots(table_state)
        shot_difficulties = {}
        for shot in feasible_shots:
            cue_ball, target_ball, pocket = shot
            difficulty = self.determine_shot_difficulty(cue_ball, target_ball, pocket)
            shot_difficulties[shot] = difficulty
        return shot_difficulties
    
    
    def dfs(self, table_state: Table, cumulative_difficulty=0, path=None):
        if path is None:
            path = []

        feasible_shots = self.simulate_feasible_shots(table_state)
        if not feasible_shots:
            remaining = len([
                b for b in table_state.balls
                if b.classification == self.table.shooter
            ])
            return cumulative_difficulty + remaining, path

        best_score = float("inf")
        best_path = path

        for cue_ball, target_ball, pocket in feasible_shots:
            new_state = copy.deepcopy(table_state)

            if new_state.simulate_shots(cue_ball, target_ball, pocket):
                shot_difficulty = self.determine_shot_difficulty(cue_ball, target_ball, pocket)
                new_path = path + [(cue_ball, target_ball, pocket)]

                total_difficulty, result_path = self.dfs(
                    new_state,
                    cumulative_difficulty + shot_difficulty,
                    new_path
                )

                if total_difficulty < best_score:
                    best_score = total_difficulty
                    best_path = result_path

        return best_score, best_path

    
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

- AI that will suggest optimal shot based on current table state. Would be interesting to have like an overlay:
    - AI overlays the path to shoot the cue ball to hit the target ball and where it wants the cue ball to leave after the shot.


- Look into the Billiards python library for physical simulation. Probably much better than whatever I would write frmo scratch.

- Do I even need a physics simulator? What the model wants to happen is never what will happen exactly in the 
actual  game, so you would need to just upload a new picture each time you wanted a new recommendation. In this 
flow, there's actually no reason to have a physics engine simulate the board.


COMPUTER VISION:
- Get a real table state from a real image of a table
    - OpenCV can probably help with ball detection & classification, but might be interesting to do it myself.
        - Edge detection for stripe ball detection, can also check for number if possible
    - Determine ball locations via image processing
    - Distinguishing cue ball? Probably needs a separate check for white color detection or something.
    - How to determine table boundaries from a picture that might have perspective distortion? 
        - Have to do some kind of perspective transform to get a top-down view or something.

        

"""