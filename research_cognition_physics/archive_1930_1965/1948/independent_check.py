"""Resolve hidden heat exchange while preserving an entire measured oscillator process."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
KELVIN_PER_GHZ = 6.62607015e-34 * 1e9 / 1.380649e-23


def occupation(freq, temp):
    return 1 / np.expm1(KELVIN_PER_GHZ * freq / temp)


def bath_weights(frequency, temps):
    cold, apparent, hot = [occupation(frequency, t) for t in temps]
    return cold, apparent, hot, (apparent - cold) / (hot - cold)


def collide(eta, hot, cold, apparent, cosine):
    a, b = np.sqrt(eta), np.sqrt(1 - eta)
    rails = np.array([[1, 0, 0], [0, a, b], [0, b, -a]])
    sine = np.sqrt(1 - cosine**2)
    mixing = np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])
    gate = rails.T @ mixing @ rails
    start = np.diag([apparent, hot, cold])
    end = gate @ start @ gate.T
    assert np.allclose(gate.T @ gate, np.eye(3)) and np.isclose(end.trace(), start.trace())
    flow = 2*eta*(1-eta)*(1-cosine)*(hot-cold)
    assert np.allclose(np.diag(end-start), [0, -flow, flow])
    # Independent check on the channel on Weyl operators, for arbitrary signal.
    for alpha in (0.1+0.4j, 1.2-0.77j, 2j):
        inputs = gate[0, 1:] * alpha
        joint = np.exp(-np.sum((np.array([hot, cold])+.5)*abs(inputs)**2))
        assert np.isclose(joint, np.exp(-(apparent+.5)*(1-cosine**2)*abs(alpha)**2))
    return flow


def calculate():
    temps = [.25, .6, .9]
    frequencies = [28.4, 80.2]
    lo, hi = [bath_weights(f, temps) for f in frequencies]
    high_mix = lo[3]*hi[2]+(1-lo[3])*hi[0]
    assert high_mix > hi[1]
    temp_like = KELVIN_PER_GHZ*frequencies[1]/np.log1p(1/high_mix)
    ratio = lambda n: n / (n+1)
    u = .8
    flows = [collide(eta, hot, cold, target, u)
             for cold, target, hot, eta in (lo, hi)]
    max_r = ratio(lo[2])
    n_cut = 0
    while 2*100*max_r**(n_cut+1) > 1e-6:
        n_cut += 1
    model = {
        'frequencies_GHz': frequencies, 'temperatures_K_cold_apparent_hot': temps,
        'fixed_weights_matching_the_low_line': lo[3],
        'high_line_occupation_single_temperature': hi[1],
        'high_line_occupation_if_weight_fixed': high_mix,
        'high_line_emission_absorption_ratios_equilibrium_and_mixed': [ratio(hi[1]), ratio(high_mix)],
        'high_line_temperature_if_weight_fixed_K': temp_like,
        'weights_matching_both_lines_if_separately_coupled': [lo[3], hi[3]],
        'per_collision_hot_to_cold_quanta_at_apparent_equilibrium': flows,
        'single_temperature_baths_each_resolved_flow': collide(lo[3], lo[1], lo[1], lo[1], u),
        'bath_cutoff_for_100_collisions_with_two_fresh_inputs_error_1e-6': n_cut,
        'actual_trace_distance_bound': 200*max_r**(n_cut+1),
    }
    def tidy(x):
        if isinstance(x, list):
            return [tidy(y) for y in x]
        return float(f'{x:.10g}') if isinstance(x, (float, np.floating)) else x
    return {k: tidy(v) for k,v in model.items()}


if __name__ == '__main__':
    result = calculate()
    wire = json.dumps(result, sort_keys=True, indent=2)+'\n'
    if '--check' in sys.argv:
        assert result == json.loads((HERE/'independent_results.json').read_bytes())
        print('1948 resolved heat and two frequency ports', hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        print(wire, end='')
