"""
Simplified numerical module for a sphere rolling without slipping down an incline.

This module is a cleaned-up, testable version of the notebook:
- removes plotting / animation
- implements equations of motion under the rolling constraint x = R * theta
- provides functions to solve motion and compute energies
"""

from dataclasses import dataclass
from typing import Sequence, Optional
import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class Params:
    """Physical parameters for the sphere-on-hill problem."""
    g: float = 9.81              # gravity (m/s^2)
    phi: float = 0.25            # slope angle (rad)
    R: float = 0.1               # sphere radius (m)
    I_over_mR2: float = 2.0 / 5  # I / (m R^2)  (solid sphere = 2/5)


def _acceleration_constant(params: Params) -> float:
    """
    Analytical constant acceleration for rolling without slipping:
    a = g * sin(phi) / (1 + I/(m R^2))
    """
    return params.g * np.sin(params.phi) / (1.0 + params.I_over_mR2)


def equations(t: float, y: Sequence[float], params: Params):
    """
    ODE right-hand side for state y = [x, xdot, theta, thetadot].

    We use the fact that rolling without slipping implies theta = x / R,
    so theta'' = x'' / R and theta' = x' / R. For a rigid sphere with
    fixed I_over_mR2 we obtain a constant linear acceleration.
    """
    x, xdot, theta, thetadot = y
    a = _acceleration_constant(params)
    xdd = a
    thetadd = xdd / params.R
    return [xdot, xdd, thetadot, thetadd]


def solve_motion(t_span: Sequence[float],
                 y0: Sequence[float],
                 params: Optional[Params] = None,
                 t_eval: Optional[np.ndarray] = None,
                 rtol: float = 1e-8,
                 atol: float = 1e-10):
    """
    Solve the motion using scipy.integrate.solve_ivp.

    Parameters
    ----------
    t_span : tuple (t0, tf)
    y0 : list-like [x0, xdot0, theta0, thetadot0]
    params : Params (optional)
    t_eval : times at which to store the computed solution
    """
    if params is None:
        params = Params()
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 201)

    sol = solve_ivp(fun=lambda t, y: equations(t, y, params),
                    t_span=tuple(t_span),
                    y0=list(y0),
                    t_eval=t_eval,
                    rtol=rtol, atol=atol,
                    method="RK45")
    return sol


def kinetic_energy(m: float, xdot: float, I_over_mR2: float, R: float, thetadot: float) -> float:
    """
    Kinetic energy: 1/2 m xdot^2 + 1/2 I thetadot^2
    where I = I_over_mR2 * m * R^2
    """
    I = I_over_mR2 * m * R * R
    ke = 0.5 * m * xdot * xdot + 0.5 * I * thetadot * thetadot
    return float(ke)


def potential_energy(m: float, x: float, phi: float, h0: float = 0.0, g: float = 9.81) -> float:
    """
    Potential energy referenced to height h0 at x=0. If the mass moves a distance x
    along the incline, vertical height decreases by x*sin(phi), so:
    V = m * g * (h0 - x * sin(phi))
    """
    return float(m * g * (h0 - x * np.sin(phi)))


def total_energy(m: float, state: Sequence[float], params: Optional[Params] = None, h0: float = 0.0) -> float:
    """
    Total mechanical energy for state = [x, xdot, theta, thetadot].
    """
    if params is None:
        params = Params()
    x, xdot, theta, thetadot = state
    ke = kinetic_energy(m, xdot, params.I_over_mR2, params.R, thetadot)
    pe = potential_energy(m, x, params.phi, h0=h0, g=params.g)
    return ke + pe

