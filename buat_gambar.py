"""Buat lima grafik dari keluaran simulasi independen."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulasi import MASS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "keluaran"
COLORS = ("#0072B2", "#E69F00", "#009E73")
SCENARIOS = (0, 35, 70)

def save(fig, number):
    fig.savefig(OUT / f"gambar_{number}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

def main():
    with np.load(OUT / "kejadian.npz") as data:
        plt.rcParams.update({"font.size": 10})
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
        for ax, side, title in zip(axes, (1, 2), ("Elektron", "Positron")):
            for pt, color in zip(SCENARIOS, COLORS):
                v = data[f"lepton{side}_{pt}"]
                ax.hist(np.hypot(v[:, 1], v[:, 2]), bins=np.linspace(0, 100, 101),
                        density=True, histtype="step", color=color, label=f"{pt} GeV")
            ax.set(title=title, xlabel=r"$p_T$ (GeV)", ylabel="Kerapatan probabilitas")
            ax.grid(alpha=.2); ax.legend(frameon=False)
        save(fig, 1)
        fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
        for pt, color in zip(SCENARIOS, COLORS):
            axes[0].hist(data[f"dy_{pt}"], bins=np.linspace(-8, 8, 65),
                         histtype="step", color=color, label=f"{pt} GeV")
            axes[1].hist(abs(data[f"dphi_{pt}"]), bins=np.linspace(0, np.pi, 41),
                         histtype="step", color=color, label=f"{pt} GeV")
        for ax, label in zip(axes, (r"$\Delta y$", r"$|\Delta\phi|$ (rad)")):
            ax.set(xlabel=label, ylabel="Jumlah kejadian")
            ax.grid(alpha=.2); ax.legend(frameon=False)
        save(fig, 2)
        fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
        for ax, pt, color in zip(axes, SCENARIOS, COLORS):
            a, b = data[f"lepton1_{pt}"], data[f"lepton2_{pt}"]
            x, y = np.hypot(a[:, 1], a[:, 2]), np.hypot(b[:, 1], b[:, 2])
            ax.scatter(x, y, s=2, alpha=.35, color=color)
            ax.set(title=f"{pt} GeV, r = {np.corrcoef(x,y)[0,1]:.3f}",
                   xlabel=r"$p_{T,e^-}$ (GeV)", ylabel=r"$p_{T,e^+}$ (GeV)")
            ax.grid(alpha=.2)
        save(fig, 3)
    with (OUT / "galat_rotasi.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    floor = 1e-16
    for row, color, marker in zip(rows, COLORS, ("o", "s", "^")):
        values = [float(row[k]) for k in ("pt", "dy", "dphi", "mass")]
        ax.plot(np.arange(4), np.maximum(values, floor), linestyle="none",
                marker=marker, color=color, label=f'{row["pt_z_GeV"]} GeV')
    ax.set(yscale="log", ylim=(floor/1.5, 1e-12), xticks=range(4),
           xticklabels=[r"$p_{T,e^-}$", r"$\Delta y$", r"$\Delta\phi$", r"$M_{ee}$"],
           xlabel="Observabel", ylabel="Galat maksimum")
    ax.grid(alpha=.2); ax.legend(frameon=False)
    save(fig, 4)
    with (OUT / "analisis_azimut.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    x = np.linspace(0, 150, 400)
    ax.plot(x, 2*np.arctan2(MASS, x), color=COLORS[0], label="Analitik")
    ax.errorbar([float(r["pt_z_GeV"]) for r in rows],
                [float(r["simulated_rad"]) for r in rows],
                yerr=[float(r["sem_rad"]) for r in rows],
                fmt="o", capsize=3, color=COLORS[1], label="Simulasi")
    ax.set(xlabel=r"$p_{T,Z}$ (GeV)", ylabel=r"$\langle |\Delta\phi|\rangle$ (rad)")
    ax.grid(alpha=.2); ax.legend(frameon=False)
    save(fig, 5)

if __name__ == "__main__":
    main()
