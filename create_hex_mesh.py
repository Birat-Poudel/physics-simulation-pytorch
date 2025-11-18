import numpy as np


def create_hexagonal_mesh_2d(width=4.0, height=2.5, center=(5, 8), tilt_angle=25):
    """Create a 2D hexagonal blob mesh"""
    cx, cy = center
    vertices = []
    
    # Create a roughly hexagonal shape with triangular mesh
    # Bottom row (4 nodes)
    vertices.append([cx - width*0.4, cy - height*0.5])
    vertices.append([cx - width*0.15, cy - height*0.5])
    vertices.append([cx + width*0.15, cy - height*0.5])
    vertices.append([cx + width*0.4, cy - height*0.5])
    
    # Second row (5 nodes)
    vertices.append([cx - width*0.5, cy - height*0.2])
    vertices.append([cx - width*0.25, cy - height*0.2])
    vertices.append([cx, cy - height*0.2])
    vertices.append([cx + width*0.25, cy - height*0.2])
    vertices.append([cx + width*0.5, cy - height*0.2])
    
    # Third row (5 nodes)
    vertices.append([cx - width*0.5, cy + height*0.1])
    vertices.append([cx - width*0.25, cy + height*0.1])
    vertices.append([cx, cy + height*0.1])
    vertices.append([cx + width*0.25, cy + height*0.1])
    vertices.append([cx + width*0.5, cy + height*0.1])
    
    # Fourth row (4 nodes)
    vertices.append([cx - width*0.35, cy + height*0.35])
    vertices.append([cx - width*0.12, cy + height*0.35])
    vertices.append([cx + width*0.12, cy + height*0.35])
    vertices.append([cx + width*0.35, cy + height*0.35])
    
    # Top row (2 nodes)
    vertices.append([cx - width*0.15, cy + height*0.5])
    vertices.append([cx + width*0.15, cy + height*0.5])
    
    vertices = np.array(vertices)
    
    # Apply rotation/tilt around center
    angle_rad = np.radians(tilt_angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    # Translate to origin, rotate, translate back
    vertices[:, 0] -= cx
    vertices[:, 1] -= cy
    
    rotated_vertices = np.zeros_like(vertices)
    rotated_vertices[:, 0] = vertices[:, 0] * cos_a - vertices[:, 1] * sin_a
    rotated_vertices[:, 1] = vertices[:, 0] * sin_a + vertices[:, 1] * cos_a
    
    rotated_vertices[:, 0] += cx
    rotated_vertices[:, 1] += cy
    
    vertices = rotated_vertices
    
    # Create edges forming triangular lattice
    edges = []
    
    # Row 1 to Row 2 connections (bottom layer)
    edges.extend([
        [0, 4], [0, 5],
        [1, 5], [1, 6],
        [2, 6], [2, 7],
        [3, 7], [3, 8]
    ])
    
    # Within Row 1
    edges.extend([[0, 1], [1, 2], [2, 3]])
    
    # Within Row 2
    edges.extend([[4, 5], [5, 6], [6, 7], [7, 8]])
    
    # Row 2 to Row 3 connections
    edges.extend([
        [4, 9], [4, 10],
        [5, 10], [5, 11],
        [6, 11], [6, 12],
        [7, 12], [7, 13],
        [8, 13]
    ])
    
    # Within Row 3
    edges.extend([[9, 10], [10, 11], [11, 12], [12, 13]])
    
    # Row 3 to Row 4 connections
    edges.extend([
        [9, 14], [10, 14], [10, 15],
        [11, 15], [11, 16],
        [12, 16], [12, 17],
        [13, 17]
    ])
    
    # Within Row 4
    edges.extend([[14, 15], [15, 16], [16, 17]])
    
    # Row 4 to Row 5 (top)
    edges.extend([
        [14, 18], [15, 18], [15, 19],
        [16, 19], [17, 19]
    ])
    
    # Within Row 5 (top)
    edges.extend([[18, 19]])
    
    # Diagonal connections for triangulation
    edges.extend([
        [1, 5], [2, 6], [2, 7],
        [5, 10], [6, 11], [7, 12], [7, 13],
        [10, 14], [11, 15], [12, 16], [11, 16],
        [15, 18], [16, 19]
    ])
    
    edges = np.array(edges)
    
    return vertices, edges
    