import matplotlib.pyplot as plt
import matplotlib.patches as patches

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


def draw_table_state(table_state, world_balls, cue_path=None, target_path=None,
                     pocket=None, out_path=None, title="Table State"):
    """
    Draws the current table state with all balls, pockets, and optional trajectories.
    
    Args:
        table_state: Table object (has .width and .height)
        world_balls: list of pymunk Bodies corresponding to balls
        cue_path: list of (x,y) tuples showing cue trajectory
        target_path: list of (x,y) tuples showing target trajectory
        pocket: optional (x,y) coordinate of target pocket
        out_path: optional file path to save the figure (e.g., 'frame.png')
        title: plot title
    """
    table_w, table_h = table_state.width, table_state.height
    ball_radius = 0.028575

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_title(title)
    ax.set_xlim(-0.1, table_w + 0.1)
    ax.set_ylim(-0.1, table_h + 0.1)
    ax.set_aspect("equal")
    ax.set_facecolor("#35654d")  # green felt

    # --- Draw pockets ---
    pockets = [
        (0.0, 0.0),
        (table_w, 0.0),
        (0.0, table_h),
        (table_w, table_h),
        (table_w / 2.0, 0.0),
        (table_w / 2.0, table_h),
    ]
    for px, py in pockets:
        pocket_circle = plt.Circle((px, py), ball_radius * 1.6, color="black", zorder=2)
        ax.add_patch(pocket_circle)

    # --- Draw trajectories ---
    if cue_path:
        ax.plot([p[0] for p in cue_path], [p[1] for p in cue_path],
                color="white", lw=1.5, alpha=0.7, label="Cue path")
    if target_path:
        ax.plot([p[0] for p in target_path], [p[1] for p in target_path],
                color="yellow", lw=1.5, alpha=0.7, label="Target path")

    # --- Draw balls ---
    for i, body in enumerate(world_balls):
        if body is None:
            continue
        x, y = body.position
        color = "white" if i == 0 else "red"
        circle = plt.Circle((x, y), ball_radius, edgecolor="black",
                            facecolor=color, lw=1.0, zorder=3)
        ax.add_patch(circle)
        ax.text(x, y, str(i), ha="center", va="center", fontsize=8, color="black")

    # --- Highlight target pocket ---
    if pocket is not None:
        ax.plot(pocket[0], pocket[1], "go", markersize=8, label="Target Pocket")

    # --- Frame and labels ---
    ax.add_patch(patches.Rectangle((0, 0), table_w, table_h,
                                   linewidth=2, edgecolor="saddlebrown", facecolor="none", zorder=1))
    ax.legend(loc="upper right", fontsize=7)
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()
