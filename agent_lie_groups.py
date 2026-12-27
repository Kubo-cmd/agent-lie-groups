#!/usr/bin/env python3
"""
Agent Lie Groups — Continuous symmetries and transformation groups.

Lie groups are smooth manifolds that are also groups, describing continuous symmetries.
For agent systems, Lie groups model:
- Continuous action spaces (rotation, translation, scaling)
- Symmetry groups of agent behaviors
- Transformation groups for state spaces
- Invariant quantities under group actions

Key concepts:
- Lie groups: smooth manifolds + group structure
- Lie algebras: tangent space at identity, infinitesimal generators
- Exponential map: algebra → group
- Representations: how groups act on vector spaces
- Invariants: quantities preserved under group action

Applications to agents:
- Model continuous action spaces
- Analyze symmetries in multi-agent coordination
- Find invariant features under transformations
- Generate smooth trajectories via geodesics
"""

import numpy as np
from numpy.typing import NDArray
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod


class LieGroup(ABC):
    """
    Abstract base class for Lie groups.
    
    A Lie group is a smooth manifold G that is also a group,
    where the group operations are smooth maps.
    """
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimension of the Lie group as a manifold."""
        pass
    
    @abstractmethod
    def identity(self) -> NDArray:
        """Return the identity element."""
        pass
    
    @abstractmethod
    def multiply(self, g1: NDArray, g2: NDArray) -> NDArray:
        """Group multiplication: g1 * g2."""
        pass
    
    @abstractmethod
    def inverse(self, g: NDArray) -> NDArray:
        """Group inverse: g⁻¹."""
        pass
    
    def exp(self, X: NDArray) -> NDArray:
        """Exponential map: Lie algebra → Lie group."""
        # Default implementation using matrix exponential
        from scipy.linalg import expm
        return expm(X)
    
    def log(self, g: NDArray) -> NDArray:
        """Logarithmic map: Lie group → Lie algebra."""
        # Default implementation using matrix logarithm
        from scipy.linalg import logm
        return logm(g)
    
    def adjoint(self, g: NDArray, X: NDArray) -> NDArray:
        """Adjoint action: Ad_g(X) = g X g⁻¹."""
        return self.multiply(self.multiply(g, X), self.inverse(g))


class SO2(LieGroup):
    """
    Special Orthogonal Group SO(2): rotations in 2D.
    
    Elements are 2×2 rotation matrices.
    Dimension: 1
    """
    
    @property
    def dimension(self) -> int:
        return 1
    
    def identity(self) -> NDArray:
        return np.eye(2)
    
    def from_angle(self, theta: float) -> NDArray:
        """Create rotation matrix from angle."""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])
    
    def to_angle(self, R: NDArray) -> float:
        """Extract angle from rotation matrix."""
        return np.arctan2(R[1, 0], R[0, 0])
    
    def multiply(self, g1: NDArray, g2: NDArray) -> NDArray:
        return g1 @ g2
    
    def inverse(self, g: NDArray) -> NDArray:
        return g.T  # Orthogonal matrices: R⁻¹ = Rᵀ
    
    def exp(self, theta: float) -> NDArray:
        """Exponential map: angle → rotation matrix."""
        return self.from_angle(theta)
    
    def log(self, R: NDArray) -> float:
        """Logarithmic map: rotation matrix → angle."""
        return self.to_angle(R)
    
    def generator(self) -> NDArray:
        """Lie algebra generator (infinitesimal rotation)."""
        return np.array([[0, -1], [1, 0]])


class SO3(LieGroup):
    """
    Special Orthogonal Group SO(3): rotations in 3D.
    
    Elements are 3×3 rotation matrices.
    Dimension: 3
    """
    
    @property
    def dimension(self) -> int:
        return 3
    
    def identity(self) -> NDArray:
        return np.eye(3)
    
    def from_axis_angle(self, axis: NDArray, angle: float) -> NDArray:
        """Create rotation matrix from axis-angle representation."""
        axis = axis / np.linalg.norm(axis)
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    def multiply(self, g1: NDArray, g2: NDArray) -> NDArray:
        return g1 @ g2
    
    def inverse(self, g: NDArray) -> NDArray:
        return g.T
    
    def exp(self, omega: NDArray) -> NDArray:
        """Exponential map: angular velocity vector → rotation matrix."""
        theta = np.linalg.norm(omega)
        if theta < 1e-10:
            return np.eye(3)
        axis = omega / theta
        return self.from_axis_angle(axis, theta)
    
    def log(self, R: NDArray) -> NDArray:
        """Logarithmic map: rotation matrix → angular velocity vector."""
        cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
        skew = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ])
        sin_theta = 0.5 * np.linalg.norm(skew)
        theta = float(np.arctan2(sin_theta, cos_theta))

        if theta < 1e-8:
            return 0.5 * skew

        if np.pi - theta < 1e-5:
            # The symmetric part has the rotation axis as its dominant
            # eigenvector near pi, without division by sin(theta).
            _, eigenvectors = np.linalg.eigh(0.5 * (R + R.T))
            axis = eigenvectors[:, -1]
            if np.dot(axis, skew) < 0.0:
                axis = -axis
            return theta * axis

        return theta / (2.0 * sin_theta) * skew
    
    def generators(self) -> List[NDArray]:
        """Lie algebra generators (3 infinitesimal rotations)."""
        L1 = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
        L2 = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]])
        L3 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
        return [L1, L2, L3]


class SE2(LieGroup):
    """
    Special Euclidean Group SE(2): rigid motions in 2D.
    
    Elements are 3×3 transformation matrices (rotation + translation).
    Dimension: 3 (1 rotation + 2 translation)
    """
    
    @property
    def dimension(self) -> int:
        return 3
    
    def identity(self) -> NDArray:
        return np.eye(3)
    
    def from_pose(self, x: float, y: float, theta: float) -> NDArray:
        """Create transformation from pose (x, y, θ)."""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([
            [c, -s, x],
            [s, c, y],
            [0, 0, 1]
        ])
    
    def to_pose(self, T: NDArray) -> Tuple[float, float, float]:
        """Extract pose (x, y, θ) from transformation matrix."""
        x, y = T[0, 2], T[1, 2]
        theta = np.arctan2(T[1, 0], T[0, 0])
        return x, y, theta
    
    def multiply(self, g1: NDArray, g2: NDArray) -> NDArray:
        return g1 @ g2
    
    def inverse(self, g: NDArray) -> NDArray:
        R = g[:2, :2]
        t = g[:2, 2]
        R_inv = R.T
        t_inv = -R_inv @ t
        result = np.eye(3)
        result[:2, :2] = R_inv
        result[:2, 2] = t_inv
        return result
    
    def exp(self, xi: NDArray) -> NDArray:
        """Exponential map: (v_x, v_y, ω) → transformation."""
        v_x, v_y, omega = xi
        theta = omega

        if abs(theta) < 1e-8:
            theta2 = theta * theta
            a = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
            b = theta / 2.0 - theta * theta2 / 24.0
        else:
            a = np.sin(theta) / theta
            b = (1.0 - np.cos(theta)) / theta

        V = np.array([[a, -b], [b, a]])
        t = V @ np.array([v_x, v_y])

        return self.from_pose(t[0], t[1], theta)

    def log(self, g: NDArray) -> NDArray:
        """Logarithmic map: transformation → (v_x, v_y, ω)."""
        theta = float(np.arctan2(g[1, 0], g[0, 0]))
        if abs(theta) < 1e-8:
            theta2 = theta * theta
            a = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
            b = theta / 2.0 - theta * theta2 / 24.0
        else:
            a = np.sin(theta) / theta
            b = (1.0 - np.cos(theta)) / theta

        determinant = a * a + b * b
        V_inverse = np.array([[a, b], [-b, a]]) / determinant
        velocity = V_inverse @ g[:2, 2]
        return np.array([velocity[0], velocity[1], theta])
    
    def generators(self) -> List[NDArray]:
        """Lie algebra generators (2 translations + 1 rotation)."""
        G1 = np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0]])  # x-translation
        G2 = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]])  # y-translation
        G3 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]])  # rotation
        return [G1, G2, G3]


class LieAlgebra:
    """
    Lie algebra: tangent space at identity with bracket operation.
    
    The Lie bracket [X, Y] = XY - YX measures non-commutativity.
    """
    
    def __init__(self, generators: List[NDArray]):
        self.generators = generators
        self.dimension = len(generators)
    
    def bracket(self, X: NDArray, Y: NDArray) -> NDArray:
        """Lie bracket: [X, Y] = XY - YX."""
        return X @ Y - Y @ X
    
    def structure_constants(self) -> NDArray:
        """
        Compute structure constants c^k_{ij} where [e_i, e_j] = Σ_k c^k_{ij} e_k.
        
        Returns tensor of shape (dim, dim, dim).
        """
        dim = self.dimension
        c = np.zeros((dim, dim, dim))
        
        for i in range(dim):
            for j in range(dim):
                bracket = self.bracket(self.generators[i], self.generators[j])
                # Decompose bracket in terms of generators
                for k in range(dim):
                    # Project onto generator k (simplified)
                    c[k, i, j] = np.trace(bracket @ self.generators[k].T) / \
                                  np.trace(self.generators[k] @ self.generators[k].T)
        
        return c
    
    def is_abelian(self, tol: float = 1e-10) -> bool:
        """Check if algebra is abelian (all brackets are zero)."""
        for i in range(self.dimension):
            for j in range(i+1, self.dimension):
                bracket = self.bracket(self.generators[i], self.generators[j])
                if np.linalg.norm(bracket) > tol:
                    return False
        return True


@dataclass
class Representation:
    """
    Representation of a Lie group on a vector space.
    
    A representation ρ: G → GL(V) maps group elements to linear transformations.
    """
    name: str
    dimension: int
    group: LieGroup
    
    @abstractmethod
    def rho(self, g: NDArray) -> NDArray:
        """Representation map: group element → matrix."""
        pass
    
    def is_faithful(self) -> bool:
        """Check if representation is faithful (injective)."""
        # Simplified: check if identity maps to identity
        return np.allclose(self.rho(self.group.identity()), np.eye(self.dimension))


class FundamentalRepresentation(Representation):
    """Fundamental (defining) representation."""
    
    def rho(self, g: NDArray) -> NDArray:
        return g  # Group elements are already matrices


class AdjointRepresentation(Representation):
    """Adjoint representation: group acts on its own Lie algebra."""
    
    def __init__(self, group: LieGroup, algebra: LieAlgebra):
        super().__init__("Adjoint", algebra.dimension, group)
        self.algebra = algebra
    
    def rho(self, g: NDArray) -> NDArray:
        """Adjoint action: Ad_g(X) = g X g⁻¹."""
        dim = self.dimension
        Ad = np.zeros((dim, dim))
        
        for i in range(dim):
            X = self.algebra.generators[i]
            Ad_X = self.group.adjoint(g, X)
            
            # Decompose Ad_X in terms of generators
            for j in range(dim):
                Ad[j, i] = np.trace(Ad_X @ self.algebra.generators[j].T) / \
                           np.trace(self.algebra.generators[j] @ self.algebra.generators[j].T)
        
        return Ad


class AgentSymmetryGroup:
    """
    Apply Lie group theory to analyze agent symmetries.
    
    Models:
    - Continuous action spaces as Lie groups
    - Symmetries of agent behaviors
    - Invariant quantities under transformations
    - Geodesic trajectories in action space
    """
    
    def __init__(self, group: LieGroup, name: str = "AgentSymmetry"):
        self.group = group
        self.name = name
        self.actions: List[Tuple[NDArray, str]] = []  # (group_element, description)
    
    def add_action(self, g: NDArray, description: str):
        """Record an agent action as a group element."""
        self.actions.append((g, description))
    
    def compose_actions(self, idx1: int, idx2: int) -> NDArray:
        """Compose two actions: g1 * g2."""
        g1, _ = self.actions[idx1]
        g2, _ = self.actions[idx2]
        return self.group.multiply(g1, g2)
    
    def inverse_action(self, idx: int) -> NDArray:
        """Compute inverse of an action."""
        g, _ = self.actions[idx]
        return self.group.inverse(g)
    
    def find_invariants(self, observable: NDArray) -> List[float]:
        """
        Find quantities invariant under group action.
        
        For rotations: norm is invariant.
        For translations: differences are invariant.
        """
        invariants = []
        
        # Norm (invariant under rotations)
        invariants.append(np.linalg.norm(observable))
        
        # Add more invariants based on group type
        if isinstance(self.group, SO2):
            # Angle is not invariant, but norm is
            pass
        elif isinstance(self.group, SE2):
            # Distance from origin is not invariant under translation
            # But relative distances are
            pass
        
        return invariants
    
    def geodesic_trajectory(self, g_start: NDArray, g_end: NDArray, 
                           num_steps: int = 10) -> List[NDArray]:
        """
        Compute geodesic (shortest path) between two group elements.
        
        Uses exponential map: γ(t) = g_start * exp(t * log(g_start⁻¹ * g_end))
        """
        g_rel = self.group.multiply(self.group.inverse(g_start), g_end)
        X = self.group.log(g_rel)
        
        trajectory = []
        for i in range(num_steps + 1):
            t = i / num_steps
            g_t = self.group.multiply(g_start, self.group.exp(t * X))
            trajectory.append(g_t)
        
        return trajectory
    
    def analyze_symmetry_structure(self) -> Dict:
        """Analyze the symmetry structure of agent actions."""
        if not self.actions:
            return {"error": "No actions recorded"}
        
        # Check if actions form a subgroup
        # (simplified: just check closure under composition)
        
        return {
            "group_type": type(self.group).__name__,
            "group_dimension": self.group.dimension,
            "num_actions": len(self.actions),
            "identity_present": any(
                np.allclose(g, self.group.identity()) for g, _ in self.actions
            ),
        }


def demo():
    """Demonstrate Lie groups for agent symmetries."""
    print("=== Agent Lie Groups Demo ===\n")
    
    # SO(2): 2D rotations
    print("=== SO(2): 2D Rotations ===\n")
    so2 = SO2()
    
    print("Creating rotations:")
    R1 = so2.from_angle(np.pi / 4)  # 45 degrees
    print(f"  R1 (45°):\n{R1}")
    
    R2 = so2.from_angle(np.pi / 2)  # 90 degrees
    print(f"\n  R2 (90°):\n{R2}")
    
    print("\nComposition R1 * R2:")
    R3 = so2.multiply(R1, R2)
    print(f"  R3 (135°):\n{R3}")
    print(f"  Angle: {np.degrees(so2.to_angle(R3)):.1f}°")
    
    print("\nInverse of R1:")
    R1_inv = so2.inverse(R1)
    print(f"  R1⁻¹:\n{R1_inv}")
    
    print("\nExponential map:")
    theta = np.pi / 3
    R_exp = so2.exp(theta)
    print(f"  exp({np.degrees(theta):.1f}°):\n{R_exp}")
    
    # SO(3): 3D rotations
    print("\n=== SO(3): 3D Rotations ===\n")
    so3 = SO3()
    
    print("Creating rotation around z-axis:")
    omega = np.array([0, 0, np.pi / 4])
    R_z = so3.exp(omega)
    print(f"  R_z:\n{R_z}")
    
    print("\nLie algebra generators:")
    generators = so3.generators()
    for i, L in enumerate(generators):
        print(f"  L{i+1}:\n{L}")
    
    # SE(2): rigid motions
    print("\n=== SE(2): Rigid Motions ===\n")
    se2 = SE2()
    
    print("Creating transformations:")
    T1 = se2.from_pose(1.0, 0.0, np.pi / 4)
    print(f"  T1 (x=1, y=0, θ=45°):\n{T1}")
    
    T2 = se2.from_pose(0.0, 1.0, np.pi / 2)
    print(f"\n  T2 (x=0, y=1, θ=90°):\n{T2}")
    
    print("\nComposition T1 * T2:")
    T3 = se2.multiply(T1, T2)
    x, y, theta = se2.to_pose(T3)
    print(f"  T3 (x={x:.2f}, y={y:.2f}, θ={np.degrees(theta):.1f}°)")
    
    # Agent symmetry analysis
    print("\n=== Agent Symmetry Analysis ===\n")
    
    agent_sym = AgentSymmetryGroup(so2, "RobotRotation")
    
    print("Recording agent actions:")
    agent_sym.add_action(so2.from_angle(0), "initial pose")
    agent_sym.add_action(so2.from_angle(np.pi / 4), "rotate 45°")
    agent_sym.add_action(so2.from_angle(np.pi / 2), "rotate 90°")
    
    for i, (g, desc) in enumerate(agent_sym.actions):
        angle = so2.to_angle(g)
        print(f"  Action {i}: {desc} (θ={np.degrees(angle):.1f}°)")
    
    print("\nComposing actions 1 and 2:")
    g_composed = agent_sym.compose_actions(1, 2)
    angle = so2.to_angle(g_composed)
    print(f"  Result: θ={np.degrees(angle):.1f}°")
    
    print("\nGeodesic trajectory from 0° to 90°:")
    trajectory = agent_sym.geodesic_trajectory(
        so2.from_angle(0),
        so2.from_angle(np.pi / 2),
        num_steps=4
    )
    for i, g in enumerate(trajectory):
        angle = so2.to_angle(g)
        print(f"  Step {i}: θ={np.degrees(angle):.1f}°")
    
    print("\nSymmetry structure:")
    structure = agent_sym.analyze_symmetry_structure()
    for key, value in structure.items():
        print(f"  {key}: {value}")
    
    # Lie algebra
    print("\n=== Lie Algebra ===\n")
    
    so3_algebra = LieAlgebra(so3.generators())
    
    print(f"Dimension: {so3_algebra.dimension}")
    print(f"Is abelian: {so3_algebra.is_abelian()}")
    
    print("\nStructure constants (sample):")
    c = so3_algebra.structure_constants()
    print(f"  c^3_{12} = {c[2, 0, 1]:.3f} (should be 1 for [L1, L2] = L3)")
    
    print("\n=== Demo Complete ===")


if __name__ == "__main__":
    demo()
