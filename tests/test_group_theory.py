import numpy as np
from src.kinematics import MZ_GEV, azimuth, boost_params_x, boost_x, invariant_mass_pair, rapidity, wrap_pi
from src.simulation import generate_scenario
from src.validation import validate_group_axioms, validate_rotation_invariance

def test_so2_axioms():
    res = validate_group_axioms(np.random.default_rng(20261211), n_trials=200)
    assert res['max_composition_err'] < 1e-12
    assert res['max_inverse_err'] < 1e-12
    assert res['max_orthogonality_err'] < 1e-12

def test_rotation_invariance_all_scenarios():
    for ptz in (0.0, 35.0, 70.0):
        s = generate_scenario(pt_z=ptz, n_events=500, seed=20261211)
        err = validate_rotation_invariance(s)['max_err']
        assert max(err.values()) < 1e-11

def test_lorentz_boost_preserves_invariant_mass():
    p_star = 0.5 * MZ_GEV
    p1 = np.array([[p_star, p_star, 0.0, 0.0]])
    p2 = np.array([[p_star, -p_star, 0.0, 0.0]])
    _, beta, gamma = boost_params_x(70.0, MZ_GEV)
    m_ee = invariant_mass_pair(boost_x(p1, beta, gamma), boost_x(p2, beta, gamma))[0]
    assert np.isclose(m_ee, MZ_GEV, atol=1e-11)

def test_wrap_pi_periodicity():
    w = wrap_pi(np.array([-np.pi, np.pi, 3.0 * np.pi]))
    assert np.all((w >= -np.pi) & (w < np.pi))
    assert np.isclose(azimuth(np.array([[0.0, 1.0, -1.0, 0.0]])), -np.pi / 4.0)
    assert np.isclose(rapidity(np.array([[10.0, 0.0, 0.0, 0.0]])), 0.0)
