import torch


class MeshDropSimulation2D:
    def __init__(self, vertices, edges, device='cpu'):
        """
        Defines an object that handles physics, simulation, and updates.
        
        Args:
            vertices: (N, 2) array of vertex positions [x, y]
            edges: (E, 2) array of edge indices
            device: 'cpu' or 'cuda'
        """
        self.device = torch.device(device)
        
        # Mesh geometry
        # We convert input arrays into PyTorch tensors
        self.vertices = torch.tensor(vertices, dtype=torch.float32, device=self.device)
        self.edges = torch.tensor(edges, dtype=torch.long, device=self.device)
        
        # Physics parameters
        # Each vertex starts with zero velocity.
        self.velocities = torch.zeros_like(self.vertices)

        # Each vertex has a mass of 1 kg.
        self.mass = torch.ones(len(self.vertices), 1, device=self.device)
        
        # Gravity is a constant vector pointing downward.
        self.gravity = torch.tensor([0.0, -9.8], device=self.device)
        
        # Ground parameters
        self.ground_height = 0.0
        self.restitution = 0.9  # Bounciness
        self.friction = 0.4
        self.damping = 0.98
        
        # Time step
        self.dt = 0.01
        
        # Edge rest lengths for spring forces
        self.compute_rest_lengths()
        self.edge_stiffness = 1000.0
        self.edge_damping = 5.0
        
    def compute_rest_lengths(self):
        """Compute initial edge lengths to maintain structure"""
        v1 = self.vertices[self.edges[:, 0]]
        v2 = self.vertices[self.edges[:, 1]]
        self.rest_lengths = torch.norm(v2 - v1, dim=1)
    
    def compute_forces(self):
        """Compute gravitational and spring forces"""
        # Gravity
        forces = self.gravity.unsqueeze(0) * self.mass
        
        # Spring forces to maintain edges
        v1_idx = self.edges[:, 0]
        v2_idx = self.edges[:, 1]
        v1 = self.vertices[v1_idx]
        v2 = self.vertices[v2_idx]
        
        # Edge vectors and current lengths
        edge_vec = v2 - v1
        current_lengths = torch.norm(edge_vec, dim=1, keepdim=True)
        edge_dir = edge_vec / (current_lengths + 1e-8)
        
        # Spring force: F = k * (current_length - rest_length) * direction
        length_diff = current_lengths - self.rest_lengths.unsqueeze(1)
        spring_forces = self.edge_stiffness * length_diff * edge_dir
        
        # Damping force
        vel1 = self.velocities[v1_idx]
        vel2 = self.velocities[v2_idx]
        rel_vel = vel2 - vel1
        damping_forces = self.edge_damping * torch.sum(rel_vel * edge_dir, dim=1, keepdim=True) * edge_dir
        
        # Apply forces to vertices
        edge_forces = spring_forces + damping_forces
        for i, (idx1, idx2) in enumerate(self.edges):
            forces[idx1] += edge_forces[i]
            forces[idx2] -= edge_forces[i]
        
        return forces
    
    def detect_collision(self):
        """Detect collision with ground plane"""
        y_coords = self.vertices[:, 1]
        collision_mask = y_coords < self.ground_height
        return collision_mask
    
    def resolve_collisions(self):
        """Resolve collisions with ground"""
        collision_mask = self.detect_collision()
        
        if collision_mask.any():
            # Move vertices above ground
            self.vertices[collision_mask, 1] = self.ground_height
            
            # Apply restitution to vertical velocity
            self.velocities[collision_mask, 1] = -self.velocities[collision_mask, 1] * self.restitution
            
            # Apply friction to horizontal velocity
            horizontal_speed = torch.abs(self.velocities[collision_mask, 0])
            friction_force = torch.clamp(horizontal_speed, max=self.friction)
            self.velocities[collision_mask, 0] *= (1 - friction_force / (horizontal_speed + 1e-8))
    
    def step(self):
        """Advance simulation by one time step"""
        # Compute forces
        forces = self.compute_forces()
        
        # Update velocities
        accelerations = forces / self.mass
        self.velocities += accelerations * self.dt
        
        # Apply damping
        self.velocities *= self.damping
        
        # Update positions
        self.vertices += self.velocities * self.dt
        
        # Resolve collisions
        self.resolve_collisions()
    
    def simulate(self, num_steps):
        """Run simulation for multiple steps"""
        trajectory = []
        for _ in range(num_steps):
            trajectory.append(self.vertices.cpu().numpy().copy())
            self.step()
        return trajectory
