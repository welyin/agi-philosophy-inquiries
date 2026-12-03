"""Sort real booked heat into two symmetric pairs of banks, with the payer retained."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def expected_sorted(n, up, down):
    def excess(p):
        return sum((k-n//2)*comb(n, k)*p**k*(1-p)**(n-k)
                   for k in range(n//2+1, n+1))
    return n*(up+down)-2*(excess(up)+excess(down))


def exact_mirrored_field(height, source, shell1, shell2):
    sites = np.array([[0., 0.], [-1., 0.], [1., 0.], [-2., 0.], [2., 0.]])
    masses = np.array([source, shell1/2, shell1/2, shell2/2, shell2/2])
    def field_at(y):
        diff = sites-np.array([0., y])
        return ((masses/np.linalg.norm(diff, axis=1)**3) @ diff)[1]
    return field_at(-height)-field_at(height)


def energy_bookkeeping(history, signs):
    # Units Delta/2. The sorted history is physically retained in local interim stores.
    n = len(history)
    central = 2*n
    temp = np.full(n, 2, int)
    banks = np.full((2, 2), n, int)
    initial = central+temp.sum()+banks.sum()
    for i, h in enumerate(history):
        central -= 2*h
        temp[i] += 2*h
        assert min(central, temp[i]) >= 0 and central+temp.sum()+banks.sum() == initial
    for i, (h, sign) in enumerate(zip(history, signs)):
        group = int(sign < 0)
        banks[group] += h
        temp[i] -= 2*h
        assert min(banks.min(), temp[i]) >= 0 and central+temp.sum()+banks.sum() == initial
    assert np.all(temp == 2)
    return -sum(history), (banks.sum(axis=1)-2*n)/2


def run():
    thermometer = json.loads((HERE.parent/"2280/inputs.json").read_bytes())
    pn, pd = thermometer["initial_thermal_excited"]
    an, ad = thermometer["angle_at_one_step_over_pi"]
    pe, angle = pn/pd, np.pi*an/ad
    excitation = pe+(1-2*pe)*np.sin(angle/2)**2*np.array([0, 1])
    up = float(np.mean((1-pe)*excitation))
    down = float(np.mean(pe*(1-excitation)))
    np.testing.assert_allclose([up, down], [15/64, 11/64])
    record = np.array(sorted([1]*15+[-1]*11+[0]*38))
    n = len(record)
    signs = np.ones(n, int)
    signs[:n//2] = -1
    x = int(record @ signs)
    assert x == 26 and signs.sum() == 0
    w1, a = energy_bookkeeping(record, signs)
    w2, b = energy_bookkeeping(record, -signs)
    assert w1 == w2 == -4
    np.testing.assert_allclose(a-b, [x, -x])
    contrast = []
    for height in [.7, 1., 2.]:
        k = 2*height*((height**2+1)**-1.5-(height**2+4)**-1.5)
        direct = exact_mirrored_field(height, w1, *a)-exact_mirrored_field(height, w2, *b)
        np.testing.assert_allclose(direct, k*x)
        # A co-located rest-mass relocation gives the identical exterior field.
        np.testing.assert_allclose(direct, exact_mirrored_field(height, 0., x, -x))
        contrast.append(round(k, 12))
    # Exhaust all balanced assignments of a smaller independently chosen ledger.
    small = np.array([1, 0, -1, 1, 0, -1, 0, 0])
    vals = []
    for selected in combinations(range(len(small)), len(small)//2):
        pair = -np.ones(len(small), int)
        pair[list(selected)] = 1
        vals.append(pair@small)
    var = lambda h: (len(h)*(h@h)-h.sum()**2)/(len(h)-1)
    np.testing.assert_allclose(np.var(vals), var(small))
    assert max(vals) == sum(abs(small))
    return {"paid_record_counts_down_still_up": [11, 38, 15],
            "payer_change_in_gap_units": int(w1), "storage_layout_A": a.tolist(), "storage_layout_B": b.tolist(),
            "branch_difference_in_each_bank_pair": [x, -x],
            "balanced_random_ledger_conditional_variance": round(float(var(record)), 12),
            "iid_unconditional_expected_optimal_contrast": round(expected_sorted(n, up, down), 12),
            "field_coefficients_at_heights_0.7_1_2": contrast,
            "units": "position in d; coefficients multiply G times active mass difference / d^2"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes() != payload:
            raise SystemExit("Changed transfer or support ledger")
    else:
        path.write_bytes(payload)
    print("2281 independent", sha256(payload).hexdigest()[:12])
