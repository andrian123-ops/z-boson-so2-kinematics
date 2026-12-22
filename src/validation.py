import numpy as np
from scipy.stats import kstwo, ks_2samp
from .kinematics import MZ_GEV, azimuth, invariant_mass_pair, rapidity, rotate_xy, rotation_matrix_so2, transverse_momentum, wrap_pi
from .simulation import EventSample

def validate_group_axioms(rng: np.random.Generator, n_trials: int = 1000):
    alphas = rng.uniform(-np.pi, np.pi, size=n_trials)
    betas = rng.uniform(-np.pi, np.pi, size=n_trials)
    eye2 = np.eye(2, dtype=float)
    err_comp = err_inv = err_ortho = 0.0
    for a, b in zip(alphas, betas):
        ra = rotation_matrix_so2(float(a))
        rb = rotation_matrix_so2(float(b))
        rab = rotation_matrix_so2(float(wrap_pi(a + b)))
        err_comp = max(err_comp, float(np.max(np.abs(ra @ rb - rab))))
        err_inv = max(err_inv, float(np.max(np.abs(ra @ ra.T - eye2))))
        err_ortho = max(err_ortho, float(np.max(np.abs(ra.T @ ra - eye2))))
    return {'max_composition_err': err_comp, 'max_inverse_err': err_inv, 'max_orthogonality_err': err_ortho}

def validate_rotation_invariance(sample: EventSample, angles_deg=(45.0, 90.0, 180.0)):
    max_err = {'pt_e_minus': 0.0, 'delta_y': 0.0, 'delta_phi': 0.0, 'm_ee': 0.0}
    ks_stats = {'pt_e_minus': 0.0, 'delta_y': 0.0}
    for deg in angles_deg:
        alpha = np.deg2rad(deg)
        pm = sample.p4_e_minus.copy(); pp = sample.p4_e_plus.copy()
        pm[:, 1:3] = rotate_xy(pm[:, 1:3], alpha)
        pp[:, 1:3] = rotate_xy(pp[:, 1:3], alpha)
        ptm = transverse_momentum(pm)
        dy = rapidity(pm) - rapidity(pp)
        dphi = wrap_pi(azimuth(pm) - azimuth(pp))
        mee = invariant_mass_pair(pm, pp)
        max_err['pt_e_minus'] = max(max_err['pt_e_minus'], float(np.max(np.abs(ptm - sample.pt_e_minus))))
        max_err['delta_y'] = max(max_err['delta_y'], float(np.max(np.abs(dy - sample.delta_y))))
        max_err['delta_phi'] = max(max_err['delta_phi'], float(np.max(np.abs(wrap_pi(dphi - sample.delta_phi)))))
        max_err['m_ee'] = max(max_err['m_ee'], float(np.max(np.abs(mee - sample.m_ee))))
        ks_stats['pt_e_minus'] = max(ks_stats['pt_e_minus'], float(ks_2samp(sample.pt_e_minus, ptm).statistic))
        ks_stats['delta_y'] = max(ks_stats['delta_y'], float(ks_2samp(sample.delta_y, dy).statistic))
    return {'max_err': max_err, 'ks_before_after': ks_stats}

def jacobian_cdf_rest_frame(pt: np.ndarray, mass_z: float = MZ_GEV) -> np.ndarray:
    p_star = 0.5 * mass_z
    ratio = np.clip(pt / p_star, 0.0, 1.0)
    return 1.0 - np.sqrt(np.maximum(1.0 - ratio**2, 0.0))

def ks_test_jacobian(pt_values: np.ndarray, mass_z: float = MZ_GEV):
    vals = np.sort(np.asarray(pt_values, dtype=float))
    n = vals.size
    cdf_t = jacobian_cdf_rest_frame(vals, mass_z)
    d_plus = np.max(np.arange(1, n + 1) / n - cdf_t)
    d_minus = np.max(cdf_t - np.arange(0, n) / n)
    stat = float(max(d_plus, d_minus))
    return {'ks_D': stat, 'ks_p': float(kstwo.sf(stat, n))}

def std_error_of_std(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    n = arr.size
    s = np.std(arr, ddof=1)
    if s == 0.0 or n < 2:
        return 0.0
    mu4 = np.mean((arr - np.mean(arr)) ** 4)
    var_s = max((mu4 - ((n - 3) / (n - 1)) * (s**4)) / n, 0.0) / (4.0 * s**2)
    return float(np.sqrt(var_s))

def summarize_sample(sample: EventSample, mass_z: float = MZ_GEV):
    reco_err = np.abs(sample.pt_z_reco - sample.pt_z_input)
    mass_err = np.abs(sample.m_ee - mass_z)
    rot = validate_rotation_invariance(sample)
    abs_dphi = np.abs(sample.delta_phi)
    out = {
        'pt_z_input': sample.pt_z_input,
        'n_events': sample.n_events,
        'pt_mean': float(np.mean(sample.pt_e_minus)),
        'pt_sem': float(np.std(sample.pt_e_minus, ddof=1) / np.sqrt(sample.n_events)),
        'dy_mean': float(np.mean(sample.delta_y)),
        'dy_sem': float(np.std(sample.delta_y, ddof=1) / np.sqrt(sample.n_events)),
        'dy_std': float(np.std(sample.delta_y, ddof=1)),
        'dy_std_err': std_error_of_std(sample.delta_y),
        'abs_dphi_mean': float(np.mean(abs_dphi)),
        'abs_dphi_sem': float(np.std(abs_dphi, ddof=1) / np.sqrt(sample.n_events)),
        'pearson_r_pt': float(np.corrcoef(sample.pt_e_minus, sample.pt_e_plus)[0, 1]),
        'm_ee_mean': float(np.mean(sample.m_ee)),
        'max_mass_err': float(np.max(mass_err)),
        'max_reco_pt_err': float(np.max(reco_err)),
        'reco_err_per_event': reco_err,
        'rotation': rot,
    }
    if np.isclose(sample.pt_z_input, 0.0):
        out['jacobian_ks'] = ks_test_jacobian(sample.pt_e_minus, mass_z)
    return out
