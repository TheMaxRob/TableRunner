# This file isn't real it's just for testing console outputs of positions, contact points, and vectors
import matplotlib.pyplot as plt
import numpy as np

# --- Given data ---
cue = np.array([0.29975399374961853, 0.0619954988360405])
target = np.array([2.1, 0.9939999999999999])
pocket = np.array([2.84, 1.42])
contact = np.array([2.05047077, 0.96548723])
aim_vec = np.array([0.88864218, 0.45860122])
ball_radius = 0.028575

# --- Derived helper line (target → pocket) ---
to_pocket = pocket - target
to_pocket /= np.linalg.norm(to_pocket)
target_to_pocket = np.vstack([target, target + to_pocket * 0.4])  # short reference line

# --- Plot setup ---
fig, ax = plt.subplots(figsize=(8, 4))
ax.set_aspect('equal', adjustable='box')
ax.set_xlim(0, 2.84)
ax.set_ylim(0, 1.42)
ax.set_title("Shot Geometry Visualization (Made Shot)")

# Table background
ax.add_patch(plt.Rectangle((0, 0), 2.84, 1.42, color="#0b5d2a", alpha=0.25, zorder=0))

# --- Draw elements ---
ax.scatter(*cue, s=300, color='white', edgecolor='black', label='Cue Ball')
ax.scatter(*target, s=300, color='blue', edgecolor='black', label='Target Ball')
ax.scatter(*pocket, s=300, color='black', label='Pocket')
ax.scatter(*contact, s=150, color='yellow', edgecolor='black', label='Contact Point')

# Aim vector (from cue toward target)
arrow_len = 0.8
ax.arrow(cue[0], cue[1],
         aim_vec[0]*arrow_len,
         aim_vec[1]*arrow_len,
         width=0.01, color='red', alpha=0.7, label='Cue Aim Vector')

# Target → pocket line
ax.plot(target_to_pocket[:,0], target_to_pocket[:,1], '--', color='purple', label='Target → Pocket')

# Ball outlines for visual contact check
for center, color in [(cue, 'gray'), (target, 'gray')]:
    ax.add_patch(plt.Circle(center, ball_radius, color='none', ec=color, lw=1.5))

# Legends & labels
ax.legend(loc='upper right')
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
plt.show()
