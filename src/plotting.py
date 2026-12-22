from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from . import DEFAULT_SEED, PTZ_SCENARIOS
from .kinematics import wrap_pi
from .simulation import EventSample

plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'font.size': 10,
    'axes.grid': True, 'grid.alpha': 0.25,
    'axes.spines.top': False, 'axes.spines.right': False,
})
COLORS = {0.0: '#1f77b4', 35.0: '#e69f00', 70.0: '#009e73'}
LABELS = {0.0: r'$p_{T,Z} = 0\ \mathrm{GeV}$', 35.0: r'$p_{T,Z} = 35\ \mathrm{GeV}$', 70.0: r'$p_{T,Z} = 70\ \mathrm{GeV}$'}
FLOOR = 1e-16

def _save(fig, out_path):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return p

def plot_fig1_pt(samples, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    bins = np.linspace(0.0, 100.0, 61)
    for ax, attr, title in zip(axes, ('pt_e_minus', 'pt_e_plus'), ('Elektron', 'Positron')):
        for ptz in PTZ_SCENARIOS:
            ax.hist(getattr(samples[ptz], attr), bins=bins, density=True, histtype='step', lw=1.6, color=COLORS[ptz], label=LABELS[ptz])
        ax.set_title(title); ax.set_xlabel(r'$p_T\ (\mathrm{GeV})$'); ax.set_xlim(0, 100); ax.legend(frameon=False, loc='upper right')
    axes[0].set_ylabel('Kerapatan probabilitas')
    return _save(fig, out_path)

def plot_fig2_dy_dphi(samples, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bins_dy = np.linspace(-8.5, 10.5, 45)
    bins_dphi = np.linspace(0.0, np.pi + 1e-6, 45)
    max_c = 0
    for ptz in PTZ_SCENARIOS:
        s = samples[ptz]
        axes[0].hist(s.delta_y, bins=bins_dy, histtype='step', lw=1.6, color=COLORS[ptz], label=LABELS[ptz])
        c, _ = np.histogram(np.abs(wrap_pi(s.delta_phi)), bins=bins_dphi)
        max_c = max(max_c, int(c.max()))
        axes[1].stairs(c, bins_dphi, lw=1.6, color=COLORS[ptz], label=LABELS[ptz])
    axes[0].set_title('Delta rapidity'); axes[0].set_xlabel(r'$\Delta y$'); axes[0].set_ylabel('Number of events'); axes[0].legend(frameon=False, loc='upper right')
    axes[1].set_title(r'$|\Delta\phi|$'); axes[1].set_xlabel(r'$|\Delta\phi|\ (\mathrm{rad})$'); axes[1].set_ylabel('Number of events')
    axes[1].set_xlim(0, np.pi); axes[1].set_ylim(0, max_c * 1.15); axes[1].legend(frameon=False, loc='upper left')
    return _save(fig, out_path)

def plot_fig3_corr(samples, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True, sharey=True)
    for ax, ptz in zip(axes, PTZ_SCENARIOS):
        s = samples[ptz]
        r = float(np.corrcoef(s.pt_e_minus, s.pt_e_plus)[0, 1])
        ax.scatter(s.pt_e_minus, s.pt_e_plus, s=3.5 if ptz > 0 else 6.0, alpha=0.22 if ptz > 0 else 0.75, color=COLORS[ptz], edgecolors='none', rasterized=True)
        ax.set_title(rf'{LABELS[ptz]}, $r = {r:.5f}$'); ax.set_xlabel(r'$p_{T,e^-}\ (\mathrm{GeV})$'); ax.set_xlim(0, 98); ax.set_ylim(0, 98)
    axes[0].set_ylabel(r'$p_{T,e^+}\ (\mathrm{GeV})$')
    return _save(fig, out_path)

def plot_fig4_reco_err(summaries, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    x = np.arange(len(PTZ_SCENARIOS))
    rng = np.random.default_rng(DEFAULT_SEED)
    for i, ptz in enumerate(PTZ_SCENARIOS):
        vals = np.maximum(np.asarray(summaries[ptz]['reco_err_per_event'], dtype=float), FLOOR)
        axes[0].scatter(i + rng.uniform(-0.18, 0.18, size=vals.size), vals, s=4, alpha=0.35, color=COLORS[ptz], edgecolors='none', label=LABELS[ptz], rasterized=True)
    axes[0].axhline(1e-13, ls='--', lw=1.2, color='black', label='Batas visual 1e-13 GeV')
    axes[0].axhline(FLOOR, ls=':', lw=1.0, color='gray')
    axes[0].set_yscale('log'); axes[0].set_xticks(x); axes[0].set_xticklabels(['0', '35', '70'])
    axes[0].set_xlabel(r'$p_{T,Z}^{\mathrm{input}}\ (\mathrm{GeV})$'); axes[0].set_ylabel(r'$|p_{T,Z}^{\mathrm{rek}} - p_{T,Z}^{\mathrm{input}}|\ (\mathrm{GeV})$')
    axes[0].set_title('Galat per kejadian'); axes[0].legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.20))

    bars_y = [max(float(summaries[ptz]['max_reco_pt_err']), FLOOR) for ptz in PTZ_SCENARIOS]
    bars = axes[1].bar(x, bars_y, width=0.55, color=[COLORS[ptz] for ptz in PTZ_SCENARIOS])
    for bar, ptz in zip(bars, PTZ_SCENARIOS):
        v = float(summaries[ptz]['max_reco_pt_err'])
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.35, '0' if v == 0.0 else f'{v:.1e}', ha='center', va='bottom', fontsize=9)
    axes[1].set_yscale('log'); axes[1].set_ylim(FLOOR * 0.5, 1e-13); axes[1].set_xticks(x); axes[1].set_xticklabels(['0', '35', '70'])
    axes[1].set_xlabel(r'$p_{T,Z}^{\mathrm{input}}\ (\mathrm{GeV})$'); axes[1].set_ylabel('Galat maksimum (GeV)'); axes[1].set_title('Ringkasan galat maksimum')
    return _save(fig, out_path)

def plot_fig5_so2_rotation(summaries, out_path):
    keys = ('pt_e_minus', 'delta_y', 'delta_phi', 'm_ee')
    labels = (r'$p_{T,e^-}\ (\mathrm{GeV})$', r'$\Delta y$', r'$\Delta\phi\ (\mathrm{rad})$', r'$M_{ee}\ (\mathrm{GeV})$')
    offsets = {0.0: -0.20, 35.0: 0.0, 70.0: 0.20}
    markers = {0.0: 'o', 35.0: 's', 70.0: '^'}
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bx = np.arange(len(keys))
    for ptz in PTZ_SCENARIOS:
        xs = bx + offsets[ptz]
        ys_raw = [float(summaries[ptz]['rotation']['max_err'][k]) for k in keys]
        ys_plot = [max(v, FLOOR) for v in ys_raw]
        ax.scatter(xs, ys_plot, marker=markers[ptz], s=55, color=COLORS[ptz], label=LABELS[ptz], zorder=3)
        for x, v, yp in zip(xs, ys_raw, ys_plot):
            if v == 0.0:
                ax.text(x, yp * 1.45, '0', ha='center', va='bottom', fontsize=8.5, color=COLORS[ptz])
    ax.set_yscale('log'); ax.set_ylim(FLOOR * 0.5, 1e-12); ax.set_xticks(bx); ax.set_xticklabels(labels)
    ax.set_xlabel('Observabel'); ax.set_ylabel('Galat maksimum setelah rotasi global'); ax.legend(frameon=True, loc='upper right')
    ax.text(0.01, 0.03, 'Catatan: nilai 0 ditempatkan pada lantai visual 1e-16.', transform=ax.transAxes, fontsize=8.5)
    return _save(fig, out_path)

def generate_all_figures(samples, summaries, out_dir):
    root = Path(out_dir)
    return {
        'fig1': plot_fig1_pt(samples, root / 'fig1_pt.png'),
        'fig2': plot_fig2_dy_dphi(samples, root / 'fig2_dy_dphi.png'),
        'fig3': plot_fig3_corr(samples, root / 'fig3_corr.png'),
        'fig4': plot_fig4_reco_err(summaries, root / 'fig4_reco_err.png'),
        'fig5': plot_fig5_so2_rotation(summaries, root / 'fig5_so2_rotation.png'),
    }
