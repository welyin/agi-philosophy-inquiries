"""Independent material, spin-selective port and unseen-mode check. No primary code imports."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Knoop et al., PRA 83, 042704; Kim et al., arXiv:1907.10289v1, sections II and III.
DATA = {
    'primary_calibration': 'https://doi.org/10.1103/PhysRevA.83.042704',
    'held_out_data': 'https://arxiv.org/pdf/1907.10289v1',
    'a_and_b_Bohr': [[54.54, 0.20], [50.78, 0.40]],
    'measured_cn_cs_mm_per_s': [[3.23, 0.18], [0.70, 0.04]],
    'measured_equal_radius_ratio': [0.193, 0.022],
    'cloud_radii_um': [168, 113],
    'prospective_equal_radius_gates_um': [20, 45],
}


def compute(d):
    (a, da), (b, db) = d['a_and_b_Bohr']
    (cn, dcn), (cs, dcs) = d['measured_cn_cs_mm_per_s']
    ratio = lambda x, y: math.sqrt((x-y)/(x+y))
    gamma = ratio(a, b)
    bound = [ratio(a-da, b+db), ratio(a+da, b-db)]
    r0, r1 = d['prospective_equal_radius_gates_um']
    radius = math.sqrt(math.prod(d['cloud_radii_um']))
    distance = radius*(math.asin(r1/radius)-math.asin(r0/radius))
    # Explicit second positive compressibility matrix with unchanged density eigenvalue.
    alt_gamma = 0.4
    a_alt = (1+alt_gamma**2)*(a+b)/2
    b_alt = (1-alt_gamma**2)*(a+b)/2
    assert math.isclose(a+b, a_alt+b_alt) and b_alt < a_alt
    # Acoustic one-pole density measure in units with first moment = 1, wave number = 1.
    def density_moments(x, y):
        w = cn*math.sqrt((x+y)/(a+b))
        return [w**(k-1) for k in (-1, 0, 1)]
    moments = [density_moments(x,y) for x,y in [(a,b),(a_alt,b_alt)]]
    assert moments[0] == moments[1]
    # Full component cross susceptibility between (1,0) and (0,1).
    # Unit residues for projectors /2; delta-like perturbation-signed sine response.
    def cross_kernel(t, g):
        return 0.5*(math.sin(cn*t)/cn-math.sin(cn*g*t)/(cn*g))
    t_probe = math.pi/(cn*gamma)
    signal = [cross_kernel(t_probe, x) for x in (gamma, alt_gamma)]
    return {'data':d, 'gamma_from_independent_scattering':gamma,
            'gamma_rectangular_bounds':bound,
            'predicted_spin_mm_per_s':cn*gamma,
            'spin_rectangular_bounds_mm_per_s':[(cn-dcn)*bound[0],(cn+dcn)*bound[1]],
            'one_width_spin_data_mm_per_s':[cs-dcs,cs+dcs],
            'equal_radius_ratio_residual':d['measured_equal_radius_ratio'][0]-gamma,
            'proposed_gate_transit_ms_density_spin':[distance/cn,distance/(cn*gamma)],
            'competitor_a_b_Bohr':[a_alt,b_alt], 'competitor_gamma':alt_gamma,
            'density_moments_in_both_models':moments,
            'orthogonal_component_cross_response_at_fixed_delay':signal,
            'competitor_ratio_clearance_above_one_reported_width':
                alt_gamma-sum(d['measured_equal_radius_ratio'])}


def stable(value):
    if isinstance(value, dict):
        return {k:stable(v) for k,v in value.items()}
    if isinstance(value, list):
        return [stable(v) for v in value]
    if isinstance(value, float):
        return float(format(value,'.12g'))
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write', action='store_true')
    group.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = stable(compute(DATA))
    path = HERE/'independent_results.json'
    if args.write:
        with path.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(result,indent=2)+'\n')
    else:
        assert json.loads(path.read_bytes()) == result
        print('3052 independent two-component sound and unobserved spin channel verified.')
