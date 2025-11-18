# Triangular Mesh Simulation (PyTorch)

This project implements a 2D **soft-body mass–spring simulation** using PyTorch. The soft body is modeled as a network of point masses connected by springs, influenced by gravity, damping, and ground collision.

## 1. Libraries

1. `torch`: Used to run all physics (forces, velocities, integration) efficiently.
2. `numpy`: Used for initial mesh creation.
3. `matplotlib`: Used for drawing and animating the simulation.
3. `Circle`: Helper class to draw round nodes.

## 2. Physics Model

### **Spring Force - Hooke’s Law**

```
F = -k * (current_length - rest_length) * direction
```

* `k`: stiffness constant
* Springs resist stretching (pull back) and compression (push outward)
* `direction`: unit vector from mass i to mass j

### **Gravity**

Applied to all vertices:

```
F_y += -9.81 * mass
```

### **Damping**

Velocity scales down each frame:

```
velocity *= damping
```

This removes energy so the blob settles.

### **Forward Euler Integration**

```
velocity += (force / mass) * dt
position += velocity * dt
```

Used in most real-time physics engines.

## 3. Ground Collision Model

When a vertex falls below y = 0:

1. Clamp its y-position to 0
2. Invert vertical velocity (bounce)
3. Reduce horizontal velocity (friction)

## 4. Code Structure

### **Initialize Mesh**

```python
positions = torch.tensor([...], dtype=torch.float32)
```

Stores vertex coordinates.

```python
velocities = torch.zeros_like(positions)
```

Each vertex starts with zero velocity.

```python
edges = [(0, 4), (1, 5), ...]
```

Defines spring connections.

```python
rest_lengths = torch.norm(positions[e0] - positions[e1], dim=1)
```

Computes each spring's original length.

## 5. Simulation Loop

```python
for t in range(num_steps):
```

Runs the simulation for each animation frame.

### **Reset forces**

```python
forces = torch.zeros_like(positions)
```

Start with no forces.

### **Compute spring forces**

```python
p0 = positions[e0]
p1 = positions[e1]
```

Read positions of the two spring endpoints.

```python
dir = p1 - p0
```

Vector from one vertex to the other.

```python
dist = torch.norm(dir)
```

Compute distance between them.

```python
dir = dir / (dist + 1e-6)
```

Normalize to unit vector.

```python
stretch = dist - rest_length
```

How much the spring is stretched or compressed.

```python
f = stiffness * stretch * dir
```

Hooke’s law force.

```python
forces[e0] +=  f
forces[e1] += -f
```

Equal and opposite forces.

### **Gravity**

```python
forces[:, 1] += -9.81 * mass
```

Adds downward gravitational force.

### **Euler Integration**

```python
velocities += (forces / mass) * dt
```

Acceleration → velocity.

```python
positions += velocities * dt
```

Velocity → position.

### **Damping**

```python
velocities *= damping
```

Reduces velocity to stabilize simulation.

### **Ground Collision**

```python
below = positions[:, 1] < 0
positions[below, 1] = 0
```

Clamp to ground plane.

```python
velocities[below, 1] *= -bounce
```

Bounce factor.

```python
velocities[below, 0] *= friction
```

Horizontal friction.

## 5. Visualization

Each frame renders:

* The ground
* All springs as lines
* Vertices as circles

This produces a smooth animation of the mesh deforming.

## 6. Future Improvements

* Volume preservation
* Bending forces
* 3D soft bodies
* CUDA acceleration
* Neural control or optimization

## 7. Running the Simulation

```bash
python3 main.py
```
