from Box2D import (b2World, b2Vec2, b2CircleShape, b2FixtureDef, b2PolygonShape, b2BodyDef)
import matplotlib.pyplot as plt
import time

# Create the physics world (no gravity)
world = b2World(gravity=(0, 0), doSleep=True)

# Table boundaries (walls)
table_width, table_height = 2.84, 1.42
wall_thickness = 0.05

# Add 4 walls
def add_wall(x, y, w, h):
    body = world.CreateStaticBody(
        position=(x, y),
        shapes=b2PolygonShape(box=(w/2, h/2))
    )
    return body

# Top, bottom, left, right
walls = [
    add_wall(table_width/2, 0, table_width, wall_thickness),             # bottom
    add_wall(table_width/2, table_height, table_width, wall_thickness),  # top
    add_wall(0, table_height/2, wall_thickness, table_height),           # left
    add_wall(table_width, table_height/2, wall_thickness, table_height)  # right
]

ball_radius = 0.028575  # standard pool ball radius (57.15 mm / 2)

def create_ball(x, y, world, restitution=0.95):
    body_def = b2BodyDef()
    body_def.position = (x, y)
    body_def.type = 2  # dynamic body
    ball = world.CreateBody(body_def)
    shape = b2CircleShape(radius=ball_radius)
    fixture = ball.CreateFixture(
        shape=shape, density=1.0, friction=0.02, restitution=restitution
    )
    return ball


def detect_collision(state):
    


cue_ball = create_ball(0.7, table_height/2, world)
target_ball = create_ball(1.4, table_height/2, world)
# Aim directly toward the target ball
initial_speed = 2.0  # m/s
cue_ball.linearVelocity = b2Vec2(initial_speed, 0)


#cue_ball.angularVelocity = 20.0  # rad/s (backspin/topspin effect)

dt = 1/60.0  # 60 Hz
positions_x, positions_y = [], []

for i in range(3000):  # simulate 5 seconds
    world.Step(dt, 10, 10)
    world.ClearForces()

    positions_x.append(cue_ball.position.x)
    positions_y.append(cue_ball.position.y)


plt.figure(figsize=(10,5))
plt.xlim(0, table_width)
plt.ylim(0, table_height)
plt.gca().set_aspect('equal', adjustable='box')
plt.plot(positions_x, positions_y, label="Cue ball path")
plt.scatter(target_ball.position.x, target_ball.position.y, color='r', label='Target ball')
plt.legend()
plt.title("Pool Shot Simulation (PyBox2D)")
plt.show()