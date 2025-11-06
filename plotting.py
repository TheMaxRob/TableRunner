import matplotlib.pyplot as plt

# Table dimensions (standard pool table scale in meters)
TABLE_W, TABLE_H = 2.84, 1.42

def draw_shot(cue_loc, target_loc, pocket_loc, contact_point, aim_vec):
    # --- Plot setup ---
    plt.figure(figsize=(8, 4))
    plt.xlim(0, TABLE_W)
    plt.ylim(0, TABLE_H)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.title("Shot Visualization – Target #2 (Missed)")

    # Draw table edges
    plt.plot([0, TABLE_W, TABLE_W, 0, 0], [0, 0, TABLE_H, TABLE_H, 0], 'k-', lw=2)

    # --- Elements ---
    plt.plot(*cue_loc, 'bo', label='Cue Ball')
    plt.plot(*target_loc, 'ro', label='Target Ball')
    plt.plot(*pocket_loc, 'go', label='Pocket')
    plt.plot(*contact_point, 'yo', label='Contact Point')

    # --- Aim vector arrow (scaled for visibility) ---
    arrow_scale = 0.5  # increase if arrow too short
    plt.arrow(cue_loc[0], cue_loc[1],
            aim_vec[0]*arrow_scale,
            aim_vec[1]*arrow_scale,
            head_width=0.03, color='b', alpha=0.7, label='Cue Aim')

    # --- Annotations ---
    plt.text(*cue_loc, " Cue", fontsize=9, ha='left', va='bottom', color='b')
    plt.text(*target_loc, " Target", fontsize=9, ha='left', va='bottom', color='r')
    plt.text(*pocket_loc, " Pocket", fontsize=9, ha='left', va='bottom', color='g')
    plt.text(*contact_point, " Contact", fontsize=9, ha='left', va='bottom', color='y')

    plt.legend()
    plt.show()
