import torch

from mesh_drop_sim import MeshDropSimulation2D
from visualize_sim import visualize_simulation_2d
from create_hex_mesh import create_hexagonal_mesh_2d


if __name__ == "__main__":
    # Create a 2D hexagonal mesh (tilted)
    vertices, edges = create_hexagonal_mesh_2d(
        width=4.0, 
        height=2.5, 
        center=(5, 8),
        tilt_angle=25  # Tilt the mesh by 25 degrees
    )
    
    print(f"2D Mesh has {len(vertices)} nodes and {len(edges)} edges")
    
    # Initialize simulation
    sim = MeshDropSimulation2D(vertices, edges, device='cpu')
    
    # Give it some initial horizontal velocity for more dynamic motion
    sim.velocities[:, 0] = torch.randn(len(vertices), device=sim.device) * 0.4
    sim.velocities[10, 0] = 1.8  # Push center-ish node
    
    # Run simulation
    print("Running 2D simulation...")
    trajectory = sim.simulate(num_steps=400)
    
    # Visualize
    print("Creating 2D visualization...")
    visualize_simulation_2d(trajectory, edges)
    print("Visualization completed!")
    