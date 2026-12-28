"""Independent reconstruction of the revised article's analytic and numerical tests."""
from pathlib import Path
import csv, platform
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import simulasi as sim

OUT = Path(__file__).resolve().parent / "keluaran"
ANGLES = np.deg2rad([45, 90, 180])

def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack((np.stack((c, -s), axis=-1),
                     np.stack((s, c), axis=-1)), axis=-2)

def group_errors():
    rng = np.random.default_rng(sim.SEED)
    a, b = rng.uniform(-np.pi, np.pi, (1000, 2)).T
    r = rotation(a)
    differences = (r @ rotation(b) - rotation(a+b),
                   r @ rotation(-a) - np.eye(2),
                   np.swapaxes(r, -1, -2) @ r - np.eye(2))
    return [float(np.linalg.norm(d, ord=np.inf, axis=(-2, -1)).max()) for d in differences]

def analytic(pt):
    return 2*np.arctan2(sim.MASS, pt)

def main():
    OUT.mkdir(exist_ok=True)
    sim.OUT = OUT
    sim.main()
    rng = np.random.default_rng(sim.SEED)
    rows, rotmax = [], dict(pt=0., mass=0., dphi=0.)
    for pt in (0, 35, 70):
        a,b = sim.simulate(rng, pt)
        o = sim.observables(a,b)
        x = np.abs(o["dphi"])
        mean, sem = float(x.mean()), float(x.std(ddof=1)/np.sqrt(sim.N))
        expected = float(analytic(pt))
        rows.append(dict(pt_z_GeV=pt, analytic_rad=expected, simulated_rad=mean,
                         sem_rad=sem, difference_in_sem=abs(mean-expected)/sem if sem>1e-12 else 0.))
        for angle in ANGLES:
            v = sim.observables(sim.rotate(a,angle),sim.rotate(b,angle))
            for key in rotmax:
                d = v[key]-o[key]
                if key=="dphi": d=sim.wrap(d)
                rotmax[key]=max(rotmax[key],float(np.abs(d).max()))
    with (OUT/"analisis_azimut.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    group=group_errors()
    with (OUT/"uji_grup.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["uji","norma_inf_maksimum","pasangan_sudut","seed"])
        for name,value in zip(("komposisi","invers","ortogonalitas"),group):
            w.writerow([name,value,1000,sim.SEED])
    with (OUT/"ringkasan_rotasi.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["observabel","maksimum","satuan"])
        for key,value in rotmax.items(): w.writerow([key,value,"rad" if key=="dphi" else "GeV"])
    print("Group:",group,"Rotation:",rotmax)
    print("Python",platform.python_version(),"NumPy",np.__version__,"SciPy",scipy.__version__,"Matplotlib",matplotlib.__version__)
    print(rows)

if __name__=="__main__": main()
