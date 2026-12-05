"""What the SAME two calorimeters see when used twice, without rethermalization."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def projectors():
    bright = np.array([1., 1., 1., 0.])/np.sqrt(3)
    hub = np.array([0., 0., 0., 1.])
    low = (np.sqrt(15)*bright + hub)/4
    high = (-bright + np.sqrt(15)*hub)/4
    dark = np.eye(4)-np.outer(bright, bright)-np.outer(hub, hub)
    single = {-3: np.outer(low, low), 0: dark, 45: np.outer(high, high)}
    both = defaultdict(lambda: np.zeros((16, 16)))
    for a, left in single.items():
        for b, right in single.items():
            both[a+b] += np.kron(left, right)
    return both


def difference(last, first):
    hist = defaultdict(float)
    for f, prob_f in last.items():
        for i, prob_i in first.items():
            hist[f-i] += prob_f*prob_i
    return hist


def mean_energy(probabilities):
    return sum(n*p/2 for n, p in probabilities.items())


def evaluate():
    material = json.loads((HERE.parent/'2134'/'inputs.json').read_bytes())
    theta = json.loads((HERE.parent/'2124'/'inputs.json').read_bytes())['k_B_T_over_link_stiffness']
    assert material['hub_detuning_over_K'] == 21 and material['squared_real_hopping_over_K_squared'] == 11.25
    spectrum = projectors()
    thermal = sum(np.exp(-n/(2*theta))*p for n, p in spectrum.items())
    thermal /= np.trace(thermal)
    initial = {n: np.trace(p@thermal) for n, p in spectrum.items()}
    max_deposit = max(initial)/2 - mean_energy(initial)
    results = []
    for sign in (1, -1):
        page = []
        for a, b in np.ndindex(4, 4):
            mid = np.ones(2)/np.sqrt(2)
            if 3 in (a, b):
                page.append(sign*mid)
            else:
                page.append(([1., 0.], [0., 1.], mid)[(a-b) % 3])
        page = np.asarray(page)
        written = thermal*(page@page.T)
        final = {n: np.trace(p@written) for n, p in spectrum.items()}
        first_heat = difference(final, initial)
        second_heat = difference(final, final)
        first_mean = mean_energy(first_heat)
        assert abs(mean_energy(second_heat)) < 1e-12
        assert np.allclose(list(second_heat.values()), [second_heat[-n] for n in second_heat])
        assert abs(first_mean-(mean_energy(final)-mean_energy(initial))) < 1e-12
        results.append(dict(hub_sign=sign, first_mean_heat_over_K=round(float(first_mean),11),
                            second_mean_heat_over_K=0, second_plus_or_minus_24K_each=round(float(second_heat[48]),12),
                            second_exactly_zero_probability=round(float(second_heat[0]),12),
                            first_plus_24K=round(float(first_heat[48]),12),
                            first_minus_24K=round(float(first_heat[-48]),12),
                            maximum_number_at_first_mean_without_discharge=int(np.floor(max_deposit/first_mean))))
    return dict(initial_mean_calorimeter_energy_over_K=round(float(mean_energy(initial)),12),
                absolute_maximum_additional_net_energy_over_K=round(float(max_deposit),12),
                all_loaded_writes=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    payload = json.dumps(evaluate(), indent=2)+'\n'
    file = HERE/'independent_results.json'
    if parser.parse_args().check:
        assert file.read_text(encoding='utf8') == payload
    else:
        file.write_text(payload, encoding='utf8')
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
