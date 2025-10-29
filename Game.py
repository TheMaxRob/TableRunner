# game.py
import copy
from Table import Table, Ball, BallType  
    

class ShotCalculator:
    def __init__(self, table: Table):
        self.table = table
    
    def determine_shot_is_feasible(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
        return True

    def determine_feasible_shots(self, table_state: Table):
        """
        Analyze table state and determine feasible shots.
        For now, returns placeholder tuples of (cue_ball, target_ball, pocket).
        """
        feasible_shots = []
        cue_ball = next((b for b in table_state.balls if b.classification == BallType.CUE), None)
        
        if cue_ball:
            for ball in table_state.balls:
                if ball.classification == table_state.shooter:
                    # Placeholder pocket positions (x, y)
                    print("checking ball:", ball)
                    pockets = [(0, 0), (2.84, 0), (0, 1.42), (2.84, 1.42)]
                    for pocket in pockets:
                        if self.determine_shot_is_feasible(cue_ball, ball, pocket):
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
    
    # Figure out how to use path to return best sequence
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
    
    def test_shot(self, cue_ball: Ball, target_ball: Ball, pocket: tuple):
        test_table = copy.deepcopy(self.table)
        success = test_table.simulate_shots(cue_ball, target_ball, pocket)
        return success

def main():
    table = Table(shooter=BallType.SOLID)
    table

# General Flow of a simulation:

"""
Computer checks all combos of cue ball -> target ball -> pocket

For each combo, simulate a shot:
    If there is a blocking ball, discard shot
    If angle is too sharp for human to realistically make, discard shot
    Calculate a difficulty score based on angle and distance
    Store shot and difficulty score
    Potentially want to square difficulties or outlier magnification to account cases where, for example, all shots are very easy but one is astronomically difficult.

    If there are no feasible shots, return None

    

This is for one simulation, but we need to run this for the entire game.
To do this, we use a DFS/backtracking approach:
    For each feasible shot:
        Simulate the shot, update game state
        Recursively call the shot simulation on the new game state
        Store cumulative difficulty for the entire sequence
        If no feasible path to win, return a difficulty score equal to the number of remaining balls

        Backtrack to previous
        Restore game state
        Return shot sequence with lowest difficulty score
    

"""