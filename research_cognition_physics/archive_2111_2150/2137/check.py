"""All sixteen physical energy states; calculate joint page and signed energy-change laws."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def paired_spectrum(star):
    single = np.zeros((4, 4))
    single[:3, 3] = single[3, :3] = -np.sqrt(star['squared_real_hopping_over_K_squared'])
    single[3, 3] = star['hub_detuning_over_K']
    h = np.kron(single, np.eye(4)) + np.kron(np.eye(4), single)
    values, basis = np.linalg.eigh(h)
    # Use integer labels in units K/2 and whole projectors at degeneracies.
    labels = np.rint(2*values).astype(int)
    assert np.max(abs(values-labels/2)) < 1e-12
    return {int(n): basis[:, labels == n] @ basis[:, labels == n].T for n in sorted(set(labels))}


def pages(hub_sign):
    rows = []
    for a in range(4):
        for b in range(4):
            mid = np.array([1., 1.])/np.sqrt(2)
            rows.append(hub_sign*mid if 3 in (a, b) else
                        ([1., 0.], [0., 1.], mid)[(a-b) % 3])
    return [np.diag(column) for column in np.asarray(rows).T]


def histogram(projectors, state, pointer):
    law = defaultdict(float)
    for n, project_i in projectors.items():
        branch = pointer @ project_i @ state @ project_i @ pointer.conj().T
        for m, project_f in projectors.items():
            law[m-n] += float(np.trace(project_f @ branch).real)
    return law


def mismatch(hist, theta):
    return max(abs(value - np.exp(w/(2*theta))*hist[-w]) for w, value in hist.items())


def evaluate():
    specification = json.loads((HERE/'inputs.json').read_bytes())
    star = json.loads((HERE/specification['star']).read_bytes())
    theta = json.loads((HERE/specification['thermal']).read_bytes())['k_B_T_over_link_stiffness']
    spec = paired_spectrum(star)
    gibbs = sum(np.exp(-n/(2*theta))*proj for n, proj in spec.items())
    gibbs /= np.trace(gibbs)
    bins = int(2*specification['signed_energy_bin_over_K'])
    rows = []
    for sign in (1, -1):
        laws = [histogram(spec, gibbs, ptr) for ptr in pages(sign)]
        assert abs(sum(sum(law.values()) for law in laws)-1) < 1e-12
        assert all(mismatch(law, theta) < 1e-12 for law in laws)
        assert all(abs(sum(p*(np.exp(-w/(2*theta))-1) for w, p in law.items())) < 1e-12 for law in laws)
        mean = sum(w*p/2 for law in laws for w, p in law.items())
        rows.append(dict(hub_sign=sign, mean_material_energy_over_K=round(mean, 11),
                         page00_plus_gap=round(laws[0][bins],12), page00_minus_gap=round(laws[0][-bins],12),
                         ratio=round(laws[0][bins]/laws[0][-bins],12)))
    leg_rotation = np.eye(4)[:, [1, 2, 0, 3]]
    rotate = np.kron(leg_rotation, leg_rotation)
    invariant = (np.eye(16) + rotate + rotate.T)/3
    population = np.trace(invariant @ gibbs)
    target = specification['simultaneous_rotation_invariant_fraction_for_competitor']
    alternative = (target/population*invariant + (1-target)/(1-population)*(np.eye(16)-invariant)) @ gibbs
    assert np.linalg.eigvalsh(alternative).min() > 0
    assert abs(np.trace(alternative)-1) < 1e-12
    for ptr in pages(1) + pages(-1):
        assert np.allclose(ptr @ invariant, invariant @ ptr)
        assert mismatch(histogram(spec, alternative, ptr), theta) < 1e-12
    leaf_a, leaf_b = specification['absolute_contact_test_leaf_pair']
    absolute = np.zeros((16, 16))
    absolute[4*leaf_a+leaf_b, 4*leaf_a+leaf_b] = 1
    competitor = histogram(spec, alternative, absolute)
    largest = max((w for w in competitor if w > 0),
                  key=lambda w: abs(competitor[w]-np.exp(w/(2*theta))*competitor[-w]))
    discrepancy = competitor[largest]-np.exp(largest/(2*theta))*competitor[-largest]
    assert abs(discrepancy) > 1e-4 and mismatch(histogram(spec, gibbs, absolute), theta) < 1e-12
    return dict(temperature_over_K=theta, common_physical_gap_over_K=bins/2, two_relative_page_devices=rows,
                original_sector_fraction=round(float(population),12), modified_sector_fraction=target,
                absolute_leaf_pair_positive_gap_over_K=largest/2,
                absolute_leaf_pair_mismatch=round(float(discrepancy),12))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    raw = json.dumps(evaluate(), indent=2)+'\n'
    target = HERE/'results.json'
    if parser.parse_args().check:
        assert target.read_text(encoding='utf8') == raw
    else:
        target.write_text(raw, encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
