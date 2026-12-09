"""All virtual paths of the six-atom material, with a locally calibratable conditional phase."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
N, DETUNING, A = 6, 0.70, 0b010101
B = A ^ 63


def diagonal(strain):
    pair = np.zeros(64)
    for word in range(64):
        for i, j in itertools.combinations(range(N), 2):
            if word & (1 << i) and word & (1 << j):
                radius = 2 * np.sin(math.pi * (i-j) / N) * (1 + strain)
                pair[word] += radius ** -6
    onsite = np.array([word.bit_count() for word in range(64)]) * -DETUNING
    return onsite + pair, -6 * pair / (1 + strain)


def path_groups(strain, hop):
    energy, derivative = diagonal(strain)
    sums, slopes = np.zeros(2), np.zeros(2)
    paths = [[], []]
    for sequence in itertools.permutations(range(N)):
        word = A
        cost, dcost = [], []
        for edge in sequence[:-1]:
            word ^= 1 << edge
            cost.append(energy[word] - energy[A])
            dcost.append(derivative[word] - derivative[A])
        assert np.all(np.array(cost) > 0)
        weight = hop**6 / np.prod(cost)
        sector = int(sequence.index(1) < sequence.index(0))
        sums[sector] += weight
        slopes[sector] -= weight * sum(np.asarray(dcost) / cost)
        paths[sector].append(weight)
    assert [len(v) for v in paths] == [360, 360]
    return sums, slopes


def hamiltonian(strain, phi, phase_slope, hop, onsite_phases=None):
    energy, derivative = diagonal(strain)
    h = np.diag(energy.astype(complex))
    dh = np.diag(derivative.astype(complex))
    for lower in range(64):
        for i in range(N):
            if lower & (1 << i):
                continue
            upper = lower | (1 << i)
            controlled = int(i == 0 and bool(lower & 2))
            offset = onsite_phases[i] if onsite_phases is not None else 0
            amp = hop * np.exp(1j * (offset + phi * controlled))
            h[upper, lower], h[lower, upper] = amp, amp.conjugate()
            slope = 1j * phase_slope * controlled * amp
            dh[upper, lower], dh[lower, upper] = slope, slope.conjugate()
    return h, dh


def exact(strain, phi, slope, hop):
    h, dh = hamiltonian(strain, phi, slope, hop)
    en, vec = np.linalg.eigh(h)
    de = np.einsum("ij,ij->j", vec[:, :2].conj(), dh @ vec[:, :2]).real
    gap = en[1] - en[0]
    return gap, (de[1] - de[0]) / gap


def predictions(hop):
    (c0, c1), (d0, d1) = path_groups(0, hop)
    ratio = c1 / c0
    phi = math.pi/2
    exact_data = {}
    for s in [0, 1, -1]:
        phase = np.exp(-1j * phi)
        sixth = c0 + c1 * phase
        rate = ((d0 + (d1 - 1j * s * c1) * phase) / sixth).real
        gap, ex_rate = exact(0, phi, s, hop)
        exact_data[str(s)] = dict(gap6=2 * abs(sixth), gap_full=gap,
                                  log_derivative6=rate, log_derivative_full=ex_rate)
    odd_exact = (exact_data["-1"]["log_derivative_full"] - exact_data["1"]["log_derivative_full"]) / 2
    odd_sixth = ratio / (1 + ratio**2)
    finite = []
    for x in [-0.02, 0.02]:
        gap0 = exact(x, phi, 0, hop)[0]
        gap1 = exact(x, phi + x, 1, hop)[0]
        finite.append(dict(strain=x, square_Ramsey_X=(1 + math.cos(phi + x))/2,
                           gap_full_s1=gap1, gap_full_s0=gap0, ratio_to_frozen_phase=gap1 / gap0))
    h0, _ = hamiltonian(0, phi, 0, hop)
    h1, _ = hamiltonian(0, phi, 0, hop, np.arange(6)/3)
    np.testing.assert_allclose(np.linalg.eigvalsh(h0), np.linalg.eigvalsh(h1), atol=1e-13)
    return dict(hop=hop, sixth_weights=[c0, c1], timed_order_ratio=ratio, odd_log_slope6=odd_sixth,
                odd_log_slope_full=odd_exact, zero_bias_extra_log_curvature6=-ratio/(1+ratio)**2,
                readings_at_zero=exact_data, withheld_at_finite_strains=finite)


def tidy(q):
    if isinstance(q, dict):
        return {k: tidy(v) for k, v in q.items()}
    if isinstance(q, list):
        return [tidy(v) for v in q]
    return float(f"{q:.7g}")


if __name__ == "__main__":
    flag = argparse.ArgumentParser()
    flag.add_argument("--check", action="store_true")
    mode = flag.parse_args()
    results = tidy({str(h): predictions(h) for h in [0.045, 0.09, 0.12]})
    out = HERE / "independent_results.json"
    if mode.check:
        assert results == json.loads(out.read_text(encoding="utf-8"))
        print("3238 independent: OK")
    else:
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
