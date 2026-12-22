from dataclasses import dataclass
import numpy as np
from . import DEFAULT_SEED, MZ_GEV, PTZ_SCENARIOS
from .kinematics import (
    azimuth, boost_params_x, boost_x, invariant_mass_pair,
    rapidity, transverse_momentum, wrap_pi,
)

@dataclass
class EventSample:
    pt_z_input: float
    n_events: int
    seed: int
    p4_e_minus: np.ndarray
    p4_e_plus: np.ndarray
    pt_e_minus: np.ndarray
    pt_e_plus: np.ndarray
    y_e_minus: np.ndarray
    y_e_plus: np.ndarray
    delta_y: np.ndarray
    phi_e_minus: np.ndarray
    phi_e_plus: np.ndarray
    delta_phi: np.ndarray
    m_ee: np.ndarray
    pt_z_reco: np.ndarray

def generate_scenario(pt_z: float, n_events: int = 10_000, seed: int = DEFAULT_SEED, mass_z: float = MZ_GEV) -> EventSample:
    rng = np.random.default_rng(seed)
    cos_theta = rng.uniform(-1.0, 1.0, size=n_events)
    phi = rng.uniform(-np.pi, np.pi, size=n_events)
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta**2, 0.0))

    p_star = 0.5 * mass_z
    px_star = p_star * sin_theta * np.cos(phi)
    py_star = p_star * sin_theta * np.sin(phi)
    pz_star = p_star * cos_theta
    e_star = np.full(n_events, p_star, dtype=float)

    p4_minus_rest = np.column_stack([e_star, px_star, py_star, pz_star])
    p4_plus_rest = np.column_stack([e_star, -px_star, -py_star, -pz_star])

    _, beta, gamma = boost_params_x(pt_z, mass_z=mass_z)
    p4_minus = boost_x(p4_minus_rest, beta=beta, gamma=gamma)
    p4_plus = boost_x(p4_plus_rest, beta=beta, gamma=gamma)

    pt_minus = transverse_momentum(p4_minus)
    pt_plus = transverse_momentum(p4_plus)
    y_minus = rapidity(p4_minus)
    y_plus = rapidity(p4_plus)
    delta_y = y_minus - y_plus
    phi_minus = azimuth(p4_minus)
    phi_plus = azimuth(p4_plus)
    delta_phi = wrap_pi(phi_minus - phi_plus)
    m_ee = invariant_mass_pair(p4_minus, p4_plus)
    pt_z_reco = pt_minus + pt_plus

    return EventSample(
        float(pt_z), int(n_events), int(seed), p4_minus, p4_plus,
        pt_minus, pt_plus, y_minus, y_plus, delta_y, phi_minus, phi_plus,
        delta_phi, m_ee, pt_z_reco,
    )

def generate_all_scenarios(scenarios=PTZ_SCENARIOS, n_events: int = 10_000, seed: int = DEFAULT_SEED, mass_z: float = MZ_GEV):
    return {float(ptz): generate_scenario(ptz, n_events, seed, mass_z) for ptz in scenarios}
