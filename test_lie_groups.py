"""Tests for Agent Lie Groups."""

import pytest
import numpy as np
from agent_lie_groups import SO2, SO3, SE2, LieAlgebra, AgentSymmetryGroup


class TestSO2:
    def test_identity(self):
        so2 = SO2()
        I = so2.identity()
        assert np.allclose(I, np.eye(2))
    
    def test_from_angle(self):
        so2 = SO2()
        R = so2.from_angle(np.pi / 2)
        expected = np.array([[0, -1], [1, 0]])
        assert np.allclose(R, expected, atol=1e-10)
    
    def test_to_angle(self):
        so2 = SO2()
        theta = np.pi / 3
        R = so2.from_angle(theta)
        recovered = so2.to_angle(R)
        assert np.isclose(recovered, theta)
    
    def test_multiply(self):
        so2 = SO2()
        R1 = so2.from_angle(np.pi / 4)
        R2 = so2.from_angle(np.pi / 4)
        R3 = so2.multiply(R1, R2)
        expected = so2.from_angle(np.pi / 2)
        assert np.allclose(R3, expected, atol=1e-10)
    
    def test_inverse(self):
        so2 = SO2()
        R = so2.from_angle(np.pi / 3)
        R_inv = so2.inverse(R)
        product = so2.multiply(R, R_inv)
        assert np.allclose(product, np.eye(2), atol=1e-10)
    
    def test_exp_log_roundtrip(self):
        so2 = SO2()
        theta = np.pi / 5
        R = so2.exp(theta)
        recovered = so2.log(R)
        assert np.isclose(recovered, theta, atol=1e-10)
    
    def test_generator(self):
        so2 = SO2()
        L = so2.generator()
        # Generator should be skew-symmetric
        assert np.allclose(L, -L.T)


class TestSO3:
    def test_identity(self):
        so3 = SO3()
        I = so3.identity()
        assert np.allclose(I, np.eye(3))
    
    def test_from_axis_angle(self):
        so3 = SO3()
        axis = np.array([0, 0, 1])
        angle = np.pi / 2
        R = so3.from_axis_angle(axis, angle)
        # Should rotate x-axis to y-axis
        x = np.array([1, 0, 0])
        rotated = R @ x
        expected = np.array([0, 1, 0])
        assert np.allclose(rotated, expected, atol=1e-10)
    
    def test_multiply(self):
        so3 = SO3()
        R1 = so3.from_axis_angle([0, 0, 1], np.pi / 4)
        R2 = so3.from_axis_angle([0, 0, 1], np.pi / 4)
        R3 = so3.multiply(R1, R2)
        expected = so3.from_axis_angle([0, 0, 1], np.pi / 2)
        assert np.allclose(R3, expected, atol=1e-10)
    
    def test_inverse(self):
        so3 = SO3()
        R = so3.from_axis_angle([1, 1, 0], np.pi / 3)
        R_inv = so3.inverse(R)
        product = so3.multiply(R, R_inv)
        assert np.allclose(product, np.eye(3), atol=1e-10)
    
    def test_exp_log_roundtrip(self):
        so3 = SO3()
        omega = np.array([0.1, 0.2, 0.3])
        R = so3.exp(omega)
        recovered = so3.log(R)
        assert np.allclose(recovered, omega, atol=1e-6)

    @pytest.mark.parametrize("angle", [
        np.pi,
        np.pi - 1e-10,
        np.pi - 1e-7,
        np.pi - 9e-6,
        np.pi - 1.1e-5,
        np.pi + 1.1e-5,
    ])
    @pytest.mark.parametrize("axis", [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, -2.0, 3.0]),
        np.array([-4.0, 1.0, 2.0]),
    ])
    def test_log_is_stable_near_pi(self, axis, angle):
        so3 = SO3()
        rotation = so3.from_axis_angle(axis, angle)
        recovered = so3.log(rotation)

        assert np.isrealobj(recovered)
        assert np.all(np.isfinite(recovered))
        assert np.allclose(so3.exp(recovered), rotation, atol=1e-7)
    
    def test_generators(self):
        so3 = SO3()
        generators = so3.generators()
        assert len(generators) == 3
        # All generators should be skew-symmetric
        for L in generators:
            assert np.allclose(L, -L.T)


class TestSE2:
    def test_identity(self):
        se2 = SE2()
        I = se2.identity()
        assert np.allclose(I, np.eye(3))
    
    def test_from_pose(self):
        se2 = SE2()
        T = se2.from_pose(1.0, 2.0, np.pi / 2)
        x, y, theta = se2.to_pose(T)
        assert np.isclose(x, 1.0)
        assert np.isclose(y, 2.0)
        assert np.isclose(theta, np.pi / 2)
    
    def test_multiply(self):
        se2 = SE2()
        T1 = se2.from_pose(1.0, 0.0, 0.0)
        T2 = se2.from_pose(0.0, 1.0, 0.0)
        T3 = se2.multiply(T1, T2)
        x, y, _ = se2.to_pose(T3)
        assert np.isclose(x, 1.0)
        assert np.isclose(y, 1.0)
    
    def test_inverse(self):
        se2 = SE2()
        T = se2.from_pose(1.0, 2.0, np.pi / 4)
        T_inv = se2.inverse(T)
        product = se2.multiply(T, T_inv)
        assert np.allclose(product, np.eye(3), atol=1e-10)

    @pytest.mark.parametrize("xi", [
        np.array([1.25, -0.75, 0.0]),
        np.array([1.25, -0.75, 1e-12]),
        np.array([-2.0, 3.0, -1e-9]),
        np.array([0.5, 2.0, np.pi - 1e-9]),
    ])
    def test_exp_log_vector_contract(self, xi):
        se2 = SE2()
        transformation = se2.exp(xi)
        recovered = se2.log(transformation)

        assert recovered.shape == (3,)
        assert np.all(np.isfinite(recovered))
        assert np.allclose(recovered, xi, atol=1e-9)
        assert np.allclose(se2.exp(recovered), transformation, atol=1e-10)
    
    def test_generators(self):
        se2 = SE2()
        generators = se2.generators()
        assert len(generators) == 3


class TestLieAlgebra:
    def test_bracket(self):
        so3 = SO3()
        algebra = LieAlgebra(so3.generators())
        L1, L2, L3 = algebra.generators
        bracket = algebra.bracket(L1, L2)
        # [L1, L2] should equal L3
        assert np.allclose(bracket, L3, atol=1e-10)
    
    def test_is_abelian(self):
        # SO(3) is not abelian
        so3 = SO3()
        algebra = LieAlgebra(so3.generators())
        assert not algebra.is_abelian()
    
    def test_structure_constants(self):
        so3 = SO3()
        algebra = LieAlgebra(so3.generators())
        c = algebra.structure_constants()
        assert c.shape == (3, 3, 3)


class TestAgentSymmetryGroup:
    def test_add_action(self):
        so2 = SO2()
        sym = AgentSymmetryGroup(so2)
        R = so2.from_angle(np.pi / 4)
        sym.add_action(R, "rotate 45°")
        assert len(sym.actions) == 1
    
    def test_compose_actions(self):
        so2 = SO2()
        sym = AgentSymmetryGroup(so2)
        R1 = so2.from_angle(np.pi / 4)
        R2 = so2.from_angle(np.pi / 4)
        sym.add_action(R1, "action 1")
        sym.add_action(R2, "action 2")
        composed = sym.compose_actions(0, 1)
        expected = so2.from_angle(np.pi / 2)
        assert np.allclose(composed, expected, atol=1e-10)
    
    def test_inverse_action(self):
        so2 = SO2()
        sym = AgentSymmetryGroup(so2)
        R = so2.from_angle(np.pi / 3)
        sym.add_action(R, "rotation")
        R_inv = sym.inverse_action(0)
        product = so2.multiply(R, R_inv)
        assert np.allclose(product, np.eye(2), atol=1e-10)
    
    def test_geodesic_trajectory(self):
        so2 = SO2()
        sym = AgentSymmetryGroup(so2)
        g_start = so2.from_angle(0)
        g_end = so2.from_angle(np.pi / 2)
        trajectory = sym.geodesic_trajectory(g_start, g_end, num_steps=4)
        assert len(trajectory) == 5  # num_steps + 1
        # First should be start, last should be end
        assert np.allclose(trajectory[0], g_start, atol=1e-10)
        assert np.allclose(trajectory[-1], g_end, atol=1e-10)

    def test_se2_geodesic_trajectory_uses_log_coordinates(self):
        se2 = SE2()
        sym = AgentSymmetryGroup(se2)
        g_start = se2.exp(np.array([0.2, -0.1, -0.3]))
        g_end = se2.exp(np.array([-0.4, 0.7, 0.9]))
        trajectory = sym.geodesic_trajectory(g_start, g_end, num_steps=8)

        assert len(trajectory) == 9
        assert np.allclose(trajectory[0], g_start, atol=1e-12)
        assert np.allclose(trajectory[-1], g_end, atol=1e-12)
    
    def test_analyze_symmetry_structure(self):
        so2 = SO2()
        sym = AgentSymmetryGroup(so2, "TestSymmetry")
        sym.add_action(so2.from_angle(0), "identity")
        sym.add_action(so2.from_angle(np.pi / 4), "rotation")
        analysis = sym.analyze_symmetry_structure()
        assert analysis["group_type"] == "SO2"
        assert analysis["group_dimension"] == 1
        assert analysis["num_actions"] == 2
        assert analysis["identity_present"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
