import numpy as np
import math
from src import sphere_hill


def test_acceleration_constant():
    """Check that the numerically obtained acceleration matches the analytic value."""
    params = sphere_hill.Params(g=9.81, phi=0.3, R=0.05, I_over_mR2=0.4)
    # start from rest
    y0 = [0.0, 0.0, 0.0, 0.0]
    t_span = (0.0, 0.5)
    t_eval = np.linspace(0.0, 0.5, 51)
    sol = sphere_hill.solve_motion(t_span, y0, params, t_eval=t_eval)
    vel = sol.y[1]  # xdot
    # estimate linear slope (acceleration) from early times using linear fit
    coeffs = np.polyfit(sol.t[:10], vel[:10], 1)
    accel_est = coeffs[0]
    accel_expected = params.g * math.sin(params.phi) / (1.0 + params.I_over_mR2)
    assert abs(accel_est - accel_expected) < 1e-2


def test_constraint_satisfied():
    """Check the rolling constraint x == R * theta holds (within numerical tolerance)."""
    params = sphere_hill.Params(g=9.81, phi=0.2, R=0.07, I_over_mR2=0.4)
    y0 = [0.0, 0.0, 0.0, 0.0]
    sol = sphere_hill.solve_motion((0.0, 1.0), y0, params)
    x = sol.y[0]
    theta = sol.y[2]
    max_diff = np.max(np.abs(x - params.R * theta))
    assert max_diff < 1e-8


def test_energy_conservation():
    """For the idealized model energy should be conserved (within numerical tolerance)."""
    params = sphere_hill.Params(g=9.81, phi=0.15, R=0.1, I_over_mR2=0.4)
    m = 1.234
    y0 = [0.0, 0.0, 0.0, 0.0]
    sol = sphere_hill.solve_motion((0.0, 2.0), y0, params)
    energies = [sphere_hill.total_energy(m, sol.y[:, i], params) for i in range(sol.y.shape[1])]
    e0 = energies[0]
    # relative variation
    rel_var = (max(energies) - min(energies)) / (abs(e0) if abs(e0) > 0 else 1.0)
    # expect energy conserved to good tolerance
    assert rel_var < 5e-4


def test_solver_outputs_shape():
    """Ensure solver returns arrays with expected shapes."""
    params = sphere_hill.Params()
    y0 = [0.0, 0.0, 0.0, 0.0]
    t_eval = np.linspace(0, 1.0, 101)
    sol = sphere_hill.solve_motion((0.0, 1.0), y0, params, t_eval=t_eval)
    assert sol.y.shape[0] == 4
    assert sol.y.shape[1] == len(t_eval)

