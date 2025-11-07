import matplotlib.pyplot as plt

# --- Data ---
cue_start = (2.3853433027189093, 0.507499350564825)
target = (1.2, 0.355)
pocket = (0, 0)
contact_point = (1.25480222, 0.37121232)
cue_final = (2.3991426421209727, 0.7957882613699334)
target_final = (1.2, 0.355)

# --- Plot setup ---
plt.figure(figsize=(6, 3))
plt.title("Cue Shot Visualization")

# Plot key points
plt.plot(*cue_start, "o", label="Cue Start", color="blue")
plt.plot(*target, "o", label="Target Ball", color="orange")
plt.plot(*pocket, "o", label="Pocket", color="green")
plt.plot(*contact_point, "x", label="Contact Point", color="red")
plt.plot(*cue_final, "s", label="Cue Final", color="purple")
plt.plot(*target_final, "s", label="Target Final", color="brown")

# Draw aim vectors
plt.arrow(
    cue_start[0], cue_start[1],
    contact_point[0] - cue_start[0],
    contact_point[1] - cue_start[1],
    head_width=0.03, length_includes_head=True,
    color="blue", alpha=0.6, label="Cue → Contact"
)

plt.arrow(
    target[0], target[1],
    pocket[0] - target[0],
    pocket[1] - target[1],
    head_width=0.03, length_includes_head=True,
    color="green", alpha=0.6, label="Target → Pocket"
)

# Set up the table view
plt.xlim(-0.1, 2.6)
plt.ylim(-0.1, 1.5)
plt.gca().set_aspect("equal", adjustable="box")
plt.legend()
plt.grid(True)
plt.xlabel("X (meters)")
plt.ylabel("Y (meters)")

plt.show()
