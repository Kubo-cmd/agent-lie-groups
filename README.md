# Agent Lie Groups

Continuous symmetries and transformation groups for agent systems.

## Overview

Lie groups are smooth manifolds that are also groups, describing continuous symmetries. For agent systems, Lie groups model continuous action spaces (rotation, translation, scaling), symmetry groups of agent behaviors, and invariant quantities under transformations.

## Core Concepts

### Lie Groups
- **SO(2)**: 2D rotations (dimension 1)
- **SO(3)**: 3D rotations (dimension 3)
- **SE(2)**: Rigid motions in 2D (dimension 3)

### Lie Algebras
- Tangent space at identity
- Infinitesimal generators
- Lie bracket [X, Y] = XY - YX
- Structure constants

### Key Operations
- **Exponential map**: Lie algebra → Lie group
- **Logarithmic map**: Lie group → Lie algebra
- **Adjoint action**: g X g⁻¹
- **Geodesics**: shortest paths in group manifold

## Installation

```bash
pip install numpy scipy
```

## Usage

```python
from agent_lie_groups import SO2, SO3, SE2

# 2D rotations
so2 = SO2()
R = so2.from_angle(np.pi / 4)  # 45° rotation
R_inv = so2.inverse(R)

# Compose rotations
R1 = so2.from_angle(np.pi / 4)
R2 = so2.from_angle(np.pi / 2)
R3 = so2.multiply(R1, R2)  # 135° rotation

# Exponential map
omega = np.array([0, 0, np.pi / 4])
R = so3.exp(omega)  # rotation from angular velocity

# Rigid motions
se2 = SE2()
T = se2.from_pose(1.0, 2.0, np.pi / 4)  # x, y, θ
x, y, theta = se2.to_pose(T)
```

## Agent Symmetry Analysis

```python
from agent_lie_groups import AgentSymmetryGroup, SO2

# Model agent actions as group elements
sym = AgentSymmetryGroup(SO2(), "RobotRotation")
sym.add_action(so2.from_angle(0), "initial pose")
sym.add_action(so2.from_angle(np.pi / 4), "rotate 45°")

# Compose actions
composed = sym.compose_actions(0, 1)

# Compute geodesic trajectory
trajectory = sym.geodesic_trajectory(
    so2.from_angle(0),
    so2.from_angle(np.pi / 2),
    num_steps=10
)

# Analyze symmetry structure
analysis = sym.analyze_symmetry_structure()
```

## Lie Algebra

```python
from agent_lie_groups import LieAlgebra, SO3

# Create Lie algebra from generators
so3 = SO3()
algebra = LieAlgebra(so3.generators())

# Compute Lie bracket
L1, L2, L3 = algebra.generators
bracket = algebra.bracket(L1, L2)  # [L1, L2] = L3

# Check if abelian
is_abelian = algebra.is_abelian()  # False for SO(3)

# Structure constants
c = algebra.structure_constants()
```

## Testing

```bash
python3 -m pytest test_lie_groups.py -v
```

All 26 tests pass.

## Applications

- **Robotics**: continuous action spaces for robot control
- **Multi-agent coordination**: symmetry analysis of coordination patterns
- **Invariant features**: quantities preserved under transformations
- **Trajectory planning**: geodesics in configuration space
- **Symmetry breaking**: detect when agents break symmetry

## Mathematical Foundation

Lie groups provide:
- Smooth manifold structure (differentiable)
- Group operations (multiplication, inverse)
- Exponential map connecting algebra to group
- Geodesics as optimal paths
- Representations for linear actions

## License

MIT

## Agent Math Series

Part of a 12-repo series applying advanced mathematics to agent systems:

- [agent-category-theory](https://github.com/Kubo-cmd/agent-category-theory) - Composition algebra
- [agent-lie-groups](https://github.com/Kubo-cmd/agent-lie-groups) - Continuous symmetry
- [agent-knot-theory](https://github.com/Kubo-cmd/agent-knot-theory) - Entanglement invariants
- [agent-tqft](https://github.com/Kubo-cmd/agent-tqft) - Topological QFT
- [agent-operad-theory](https://github.com/Kubo-cmd/agent-operad-theory) - Multi-input composition
- [agent-homotopy-type-theory](https://github.com/Kubo-cmd/agent-homotopy-type-theory) - Identity types
- [agent-topos-theory](https://github.com/Kubo-cmd/agent-topos-theory) - Logic and geometry
- [agent-sheaf-theory](https://github.com/Kubo-cmd/agent-sheaf-theory) - Local-to-global data
- [agent-representation-theory](https://github.com/Kubo-cmd/agent-representation-theory) - Symmetry representations
- [agent-information-geometry](https://github.com/Kubo-cmd/agent-information-geometry) - Fisher information
- [agent-wasserstein-geometry](https://github.com/Kubo-cmd/agent-wasserstein-geometry) - Optimal transport
- [agent-memory-topology](https://github.com/Kubo-cmd/agent-memory-topology) - Persistent homology

