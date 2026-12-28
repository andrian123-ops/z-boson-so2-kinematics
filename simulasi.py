"""Independent reconstruction of the article's isotropic two-body model."""
from pathlib import Path
import csv
import platform
import numpy as np
import scipy
from scipy.stats import kstest

SEED = 20261211
N = 10_000
MASS = 91.1876
OUT = Path(__file__).resolve().parent / "keluaran"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def observables(a, b):
    total = a + b
    pt = np.hypot(a[:, 1], a[:, 2])
    y1 = np.arctanh(np.clip(a[:, 3] / a[:, 0], -1 + 1e-16, 1 - 1e-16))
    y2 = np.arctanh(np.clip(b[:, 3] / b[:, 0], -1 + 1e-16, 1 - 1e-16))
    dphi = wrap(np.arctan2(a[:, 2], a[:, 1]) - np.arctan2(b[:, 2], b[:, 1]))
    mass = np.sqrt(np.maximum(0, total[:, 0]**2 - np.sum(total[:, 1:]**2, axis=1)))
    return dict(pt=pt, dy=y1-y2, dphi=dphi, mass=mass,
                pt_z=np.hypot(total[:, 1], total[:, 2]))


def rotate(a, angle):
    c, s = np.cos(angle), np.sin(angle)
    v = a.copy()
    v[:, 1] = c*a[:, 1] - s*a[:, 2]
    v[:, 2] = s*a[:, 1] + c*a[:, 2]
    return v


def simulate(rng, pt_z):
    cost = rng.uniform(-1, 1, N)
    phi = rng.uniform(-np.pi, np.pi, N)
    p = MASS/2
    sint = np.sqrt(1-cost**2)
    xyz = p*np.column_stack((sint*np.cos(phi), sint*np.sin(phi), cost))
    a = np.column_stack((np.full(N, p), xyz))
    b = np.column_stack((np.full(N, p), -xyz))
    energy = np.hypot(MASS, pt_z)
    beta, gamma = pt_z/energy, energy/MASS
    for v in (a, b):
        e, px = v[:, 0].copy(), v[:, 1].copy()
        v[:, 0] = gamma*(e+beta*px)
        v[:, 1] = gamma*(px+beta*e)
    return a, b


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows, errors, arrays = [], [], {}
    for pt_z in (0, 35, 70):
        a, b = simulate(rng, pt_z)
        obs = observables(a, b)
        arrays[f"lepton1_{pt_z}"] = a
        arrays[f"lepton2_{pt_z}"] = b
        for name, values in obs.items():
            arrays[f"{name}_{pt_z}"] = values
        row = {"pt_z_GeV": pt_z, "n": N}
        for key, v in (("pt", obs["pt"]), ("dy", obs["dy"]), ("abs_dphi", abs(obs["dphi"]))):
            row[key+"_mean"] = float(v.mean())
            row[key+"_sem"] = float(v.std(ddof=1)/np.sqrt(N))
            row[key+"_sd"] = float(v.std(ddof=1))
        row["pearson_pt"] = float(np.corrcoef(obs["pt"], np.hypot(b[:, 1], b[:, 2]))[0, 1])
        if pt_z == 0:
            def cdf(x):
                return 1-np.sqrt(np.maximum(0, 1-(np.asarray(x)/ (MASS/2))**2))
            ks = kstest(obs["pt"], cdf)
            row.update(ks_D=float(ks.statistic), ks_p=float(ks.pvalue))
        rows.append(row)
        err = {key: 0.0 for key in ("pt", "dy", "dphi", "mass", "pt_z")}
        for angle in np.deg2rad([45, 90, 180]):
            rotated = observables(rotate(a, angle), rotate(b, angle))
            for key in err:
                diff = rotated[key] - obs[key]
                if key == "dphi":
                    diff = wrap(diff)
                err[key] = max(err[key], float(np.max(np.abs(diff))))
        errors.append({"pt_z_GeV": pt_z, **err})
    for filename, records in (("metrik.csv", rows), ("galat_rotasi.csv", errors)):
        fields = list(dict.fromkeys(k for row in records for k in row))
        with (OUT / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    np.savez_compressed(OUT / "kejadian.npz", **arrays)
    (OUT / "versi.txt").write_text(
        f"Python {platform.python_version()}\nNumPy {np.__version__}\n"
        f"SciPy {scipy.__version__}\nGenerator {type(rng.bit_generator).__name__}\n"
        f"Seed {SEED}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
