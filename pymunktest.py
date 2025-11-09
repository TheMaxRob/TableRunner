import pymunk
import pymunk.pygame_util
import math

# --- constants ---
TABLE_W, TABLE_H = 2.84, 1.42
BALL_RADIUS = 0.028575
BALL_MASS   = 0.17     # ~ typical pool ball mass in kg

def create_ball(space, pos, color=(255,255,255), elasticity=0.95, friction=0.2):
    moment = pymunk.moment_for_circle(BALL_MASS, 0, BALL_RADIUS)
    body = pymunk.Body(BALL_MASS, moment)
    body.position = pos
    shape = pymunk.Circle(body, BALL_RADIUS)
    shape.elasticity = elasticity
    shape.friction = friction
    shape.color = color
    space.add(body, shape)
    return body, shape

def create_table(space):
    static = space.static_body
    walls = [
        pymunk.Segment(static, (0,0), (TABLE_W,0), 0.02),
        pymunk.Segment(static, (0,TABLE_H), (TABLE_W,TABLE_H), 0.02),
        pymunk.Segment(static, (0,0), (0,TABLE_H), 0.02),
        pymunk.Segment(static, (TABLE_W,0), (TABLE_W,TABLE_H), 0.02)
    ]
    for w in walls:
        w.elasticity = 0.95
        w.friction   = 0.075
    space.add(*walls)

def run_shot():
    space = pymunk.Space()
    space.gravity = (0,0)
    create_table(space)

    cue, _ = create_ball(space, (0.55,0.71), color=(255,255,255))
    target, _ = create_ball(space, (1.35,1.37214), color=(0,0,255))

    # Aim toward contact point just like before
    pocket = (1.42,1.42)
    to_pocket = (pocket[0]-target.position.x, pocket[1]-target.position.y)
    dist = math.hypot(*to_pocket)
    to_pocket = (to_pocket[0]/dist, to_pocket[1]/dist)
    contact_point = (target.position.x - to_pocket[0]*BALL_RADIUS*2,
                     target.position.y - to_pocket[1]*BALL_RADIUS*2)

    aim_vec = (contact_point[0]-cue.position.x, contact_point[1]-cue.position.y)
    dist = math.hypot(*aim_vec)
    aim_vec = (aim_vec[0]/dist, aim_vec[1]/dist)

    cue.velocity = (aim_vec[0]*2.0, aim_vec[1]*2.0)  # 2 m/s initial shot

    for i in range(600):
        space.step(1/120)

    print("Cue final:", cue.position)
    print("Target final:", target.position)

if __name__ == "__main__":
    run_shot()
