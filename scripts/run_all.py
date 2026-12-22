import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import DEFAULT_SEED, MZ_GEV, PTZ_SCENARIOS
from src.plotting import generate_all_figures
from src.simulation import generate_all_scenarios
from src.validation import summarize_sample, validate_group_axioms

def main(n_events: int = 10_000, seed: int = DEFAULT_SEED):
    out_tables = ROOT / 'outputs' / 'tables'
    out_figures = ROOT / 'outputs' / 'figures'
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    axioms = validate_group_axioms(np.random.default_rng(seed), n_trials=1000)
    samples = generate_all_scenarios(PTZ_SCENARIOS, n_events, seed, MZ_GEV)
    summaries = {ptz: summarize_sample(samples[ptz], MZ_GEV) for ptz in PTZ_SCENARIOS}

    rows = []
    payload = {'metadata': {'seed': seed, 'n_events': n_events, 'mass_z_gev': MZ_GEV}, 'group_axioms': axioms, 'scenarios': {}}
    for ptz in PTZ_SCENARIOS:
        s = summaries[ptz]
        rot = s['rotation']['max_err']
        ks_rot = s['rotation']['ks_before_after']
        jac = s.get('jacobian_ks', {})
        payload['scenarios'][str(ptz)] = {k: v for k, v in s.items() if k != 'reco_err_per_event'}
        rows.append({
            'pt_z_input_gev': ptz, 'n_events': s['n_events'],
            'pt_mean_gev': s['pt_mean'], 'pt_sem_gev': s['pt_sem'],
            'dy_mean': s['dy_mean'], 'dy_sem': s['dy_sem'], 'dy_std': s['dy_std'], 'dy_std_err': s['dy_std_err'],
            'abs_dphi_mean_rad': s['abs_dphi_mean'], 'abs_dphi_sem_rad': s['abs_dphi_sem'],
            'pearson_r_pt': s['pearson_r_pt'], 'm_ee_mean_gev': s['m_ee_mean'],
            'max_mass_err_gev': s['max_mass_err'], 'max_reco_pt_err_gev': s['max_reco_pt_err'],
            'rot_err_pt_e_minus_gev': rot['pt_e_minus'], 'rot_err_delta_y': rot['delta_y'],
            'rot_err_delta_phi_rad': rot['delta_phi'], 'rot_err_m_ee_gev': rot['m_ee'],
            'ks_rot_pt': ks_rot['pt_e_minus'], 'ks_rot_dy': ks_rot['delta_y'],
            'jacobian_ks_D': jac.get('ks_D', ''), 'jacobian_ks_p': jac.get('ks_p', ''),
        })

    (out_tables / 'summary_metrics.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    with (out_tables / 'summary_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    figs = generate_all_figures(samples, summaries, out_figures)
    print('OK | axioms:', axioms)
    print('Figures:', {k: str(v) for k, v in figs.items()})

if __name__ == '__main__':
    main()
