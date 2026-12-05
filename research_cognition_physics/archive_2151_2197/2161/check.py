"""Reproduce accepted joint-bin overlap and the independent phase intervention."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def near(x, y, tol=1e-12):
    assert abs(x-y) <= tol, (x, y)


def coefficient(h, v):
    return sum(math.sqrt(a*b) for a, b in zip(h, v, strict=True))


def marginals(row):
    a, b, c, d = row
    return [[a+b, c+d], [a+c, b+d]]


def density(h, v, leak, z):
    # Basis R,A,B, V=1. HHV is orthogonal to both corrected Bell targets.
    matrix = [[0j]*8 for _ in range(8)]
    matrix[0][0], matrix[7][7], matrix[1][1] = h, v, leak
    matrix[0][7], matrix[7][0] = -z, -z.conjugate()
    return matrix


def overlap(matrix, vector):
    return sum((ai.conjugate()*matrix[i][j]*aj).real
               for i, ai in enumerate(vector) for j, aj in enumerate(vector))


def corrected_bell(matrix):
    result = 0
    for sign in [-1, 1]:
        # Middle photon in an X eigenstate; keep both signs with actual weights.
        vec = [0.0]*8
        for middle, bit in itertools.product(range(2), repeat=2):
            index = 4*bit + 2*middle + bit
            vec[index] = sign**middle * (-sign)**bit / 2
        result += overlap(matrix, vec)
    return result


def equatorial(matrix, angle):
    # X_angle at each of three stations; n verticals in the input.
    return sum((matrix[i][7-i]*cmath.exp(1j*angle*(3-2*i.bit_count()))).real
               for i in range(8))


def recover_z(matrix):
    angles = [2*math.pi*j/8 for j in range(8)]
    return -sum(cmath.exp(-3j*t)*equatorial(matrix, t) for t in angles)/8


def run():
    inputs = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    printed, design = inputs['printed'], inputs['proposed']
    fm, fp = printed['minus'], printed['plus']
    p, visibility = fm+fp, fm-fp
    threshold = visibility/p
    delta = printed['half_last_digit']
    hrow, vrow = design['HHH_conditional'], design['VVV_conditional']
    near(sum(hrow), 1)
    near(sum(vrow), 1)
    for h, v in zip(marginals(hrow), marginals(vrow), strict=True):
        near(coefficient(h, v), 1)
    observed = coefficient(hrow, vrow)
    cutoff = (1-threshold)/(1-observed)
    masked = {}
    for acceptance in design['acceptance_examples']:
        all_h = [acceptance*x for x in hrow]+[1-acceptance]
        all_v = [acceptance*x for x in vrow]+[1-acceptance]
        total = coefficient(all_h, all_v)
        near(total, acceptance*observed+1-acceptance)
        masked[str(acceptance)] = {'max_overlap':total, 'passes_central_test':total >= threshold}
    near(cutoff*observed+1-cutoff, threshold)

    # Such an imbalance gives exactly the reported polarization purity.
    leak = 1-p
    difference = math.sqrt(2*(printed['purity']-leak**2)-p**2-visibility**2)
    h, v = (p+difference)/2, (p-difference)/2
    amp = math.sqrt(h*v)
    theta = math.acos(visibility/(2*amp))
    baseline = density(h, v, leak, visibility/2+0j)
    near(sum(abs(x)**2 for row in baseline for x in row), printed['purity'])
    near(corrected_bell(baseline), fm)
    ghz_fidelities = []
    for sign in [-1, 1]:
        vec = [0.0]*8
        vec[0], vec[7] = 1/math.sqrt(2), sign/math.sqrt(2)
        ghz_fidelities.append(overlap(baseline, vec))
    for actual, target in zip(ghz_fidelities, [fm, fp], strict=True):
        near(actual, target)

    settings = design['randomized_phase_steps_rad']
    predictions = {}
    for hand in [-1, 1]:
        band_data = []
        for band in [-1, 1]:
            z = amp*cmath.exp(1j*hand*band*theta)/2
            state = density(h/2, v/2, leak/2, z)
            near(abs(recover_z(state)-z), 0)
            # Test rejection of first harmonics (coherences of other word pairs).
            state[1][1], state[6][6] = leak/4, leak/4
            state[1][6], state[6][1] = leak*(1+1j)/8, leak*(1-1j)/8
            near(abs(recover_z(state)-z), 0)
            band_data.append((band, z))
        values = []
        for tilt in settings:
            transformed = sum(z*cmath.exp(-1j*band*tilt) for band, z in band_data)
            direct = corrected_bell(density(h, v, leak, transformed))
            near(direct, p/2+amp*math.cos(hand*theta-tilt))
            values.append(direct)
        predictions[str(hand)] = values
    near(predictions['1'][1], predictions['-1'][2])
    near(predictions['-1'][1], predictions['1'][2])
    width = design['illustrative_half_width_GHz']
    spacing = design['illustrative_two_bin_separation_GHz']
    delay_ps = 500/spacing
    finite_error_rad = 2*math.pi*delay_ps*width/1000
    return {'population':p, 'signed_contrast':visibility, 'minimal_joint_BC':threshold,
            'minimal_joint_BC_rounding_only':(visibility-2*delta)/p,
            'joint_BC_example':observed, 'single_arm_BCs':[1,1],
            'max_common_retention_for_example':cutoff, 'retained_tests':masked,
            'candidate_populations_HHH_VVV_HHV':[h,v,leak], 'reconstructed_purity':printed['purity'],
            'theta_rad':theta, 'third_harmonic_settings':8,
            'corrected_partner_Bell_by_hand_for_masks_0_plus_minus':predictions,
            'broad_band_max_abs_Bell_error':amp*design['phase_mask_tolerance_rad'],
            'narrow_band_delay_ps':delay_ps, 'narrow_band_max_phase_error_rad':finite_error_rad,
            'narrow_band_max_abs_Bell_error':amp*finite_error_rad}


def rounded(value):
    if isinstance(value, float):
        return round(value, 10)
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k:rounded(v) for k, v in value.items()}
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = rounded(run())
    output = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False)
    if args.check:
        assert result == json.loads((HERE/'results.json').read_text(encoding='utf8'))
        print('2161 joint spectrum and partner holdout verified', hashlib.sha256(output.encode()).hexdigest()[:12])
    else:
        print(output)
