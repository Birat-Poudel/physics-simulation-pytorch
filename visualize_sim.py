import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

def visualize_simulation_2d(trajectory, edges, save_as=None):
    """Create 2D animation of the falling mesh"""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    all_verts = np.concatenate(trajectory, axis=0)
    x_min, x_max = all_verts[:, 0].min() - 2, all_verts[:, 0].max() + 2
    y_min, y_max = -1, all_verts[:, 1].max() + 2
    
    ax.set_xlim([x_min, x_max])
    ax.set_ylim([y_min, y_max])
    ax.set_aspect('equal')
    ax.set_facecolor('#E8F4F8')
    ax.set_xlabel('X Position', fontsize=12)
    ax.set_ylabel('Y Position', fontsize=12)
    
    def update(frame):
        ax.clear()
        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        ax.set_aspect('equal')
        ax.set_facecolor('#E8F4F8')
        ax.set_xlabel('X Position', fontsize=12)
        ax.set_ylabel('Y Position', fontsize=12)
        ax.set_title(f'2D Mesh Drop Simulation - Frame {frame}', fontsize=14, fontweight='bold')
        
        # Draw ground with brick pattern
        ground_y = 0
        ax.axhline(y=ground_y, color='#2C3E50', linewidth=8, zorder=1)
        for i in range(int(x_min), int(x_max) + 1, 2):
            ax.add_patch(plt.Rectangle((i, -0.5), 1.8, 0.5, 
                                      facecolor='#34495E', edgecolor='#2C3E50', linewidth=2))
        
        vertices = trajectory[frame]
        
        # Draw edges in black
        for edge in edges:
            v1, v2 = vertices[edge[0]], vertices[edge[1]]
            
            ax.plot([v1[0], v2[0]], [v1[1], v2[1]], 
                   color='#000000', linewidth=3, alpha=0.9, zorder=2)
        
        # Draw nodes in blue with glow effect
        for vertex in vertices:
            # Glow effect
            glow = Circle((vertex[0], vertex[1]), 0.25, 
                         color='#3498DB', alpha=0.3, zorder=3)
            ax.add_patch(glow)
            
            # Main node
            node = Circle((vertex[0], vertex[1]), 0.15, 
                         color='#3498DB', edgecolor='#1F618D', linewidth=2.5, zorder=4)
            ax.add_patch(node)
        
        ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
        
    anim = FuncAnimation(fig, update, frames=len(trajectory), interval=50, repeat=True)
    
    if save_as:
        anim.save(save_as, writer='pillow', fps=20)
    
    plt.tight_layout()
    plt.show()
