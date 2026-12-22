import numpy as np

MZ_GEV = 91.1876

def wrap_pi(angle):
    arr = np.asarray(angle, dtype=float)
    return (arr + np.pi) % (2.0 * np.pi) - np.pi

def rotation_matrix_so2(alpha: float) -> np.ndarray:
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[c, -s], [s, c]], dtype=float)

def rotate_xy(p_xy: np.ndarray, alpha: float) -> np.ndarray:
    r = rotation_matrix_so2(alpha)
    return np.asarray(p_xy, dtype=float) @ r.T

def boost_params_x(pt_z: float, mass_z: float = MZ_GEV):
    e_z = float(np.hypot(mass_z, pt_z))
    beta = float(pt_z / e_z)
    gamma = float(e_z / mass_z)
    return e_z, beta, gamma

def boost_x(p4: np.ndarray, beta: float, gamma: float) -> np.ndarray:
    arr = np.asarray(p4, dtype=float)
    out = arr.copy()
    e, px = arr[..., 0], arr[..., 1]
    out[..., 0] = gamma * (e + beta * px)
    out[..., 1] = gamma * (px + beta * e)
    return out

def transverse_momentum(p4: np.ndarray) -> np.ndarray:
    arr = np.asarray(p4, dtype=float)
    return np.hypot(arr[..., 1], arr[..., 2])

def rapidity(p4: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    arr = np.asarray(p4, dtype=float)
    e, pz = arr[..., 0], arr[..., 3]
    return 0.5 * np.log(np.maximum(e + pz, eps) / np.maximum(e - pz, eps))

def azimuth(p4: np.ndarray) -> np.ndarray:
    arr = np.asarray(p4, dtype=float)
    return np.arctan2(arr[..., 2], arr[..., 1])

def invariant_mass_pair(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    p_tot = np.asarray(p1, dtype=float) + np.asarray(p2, dtype=float)
    m2 = p_tot[..., 0] ** 2 - np.sum(p_tot[..., 1:] ** 2, axis=-1)
    return np.sqrt(np.maximum(m2, 0.0))
