"""Round 2954. Far-field dispersion and two-mode covariance, independent of main code."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def monotone_root(fn, target, lo, hi):
    assert fn(lo) <= target <= fn(hi)
    for _ in range(72):
        mid = (lo + hi) / 2
        if fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calculate():
    # Journal version, printed values. Energy scale from its own c_out and gradient.
    h, k = 6.62607015e-34, 1.380649e-23
    thermal_hz = 0.351e-9 * k / h
    outer, inner, vo, vi = 0.519, 0.31, 0.229, 0.90
    eo = thermal_hz / 0.125
    ei = eo * (inner / outer) ** 2
    mi, mo = vi / inner, vo / outer
    star = (mi + math.sqrt(mi * mi + 8)) / 4
    fold_w = math.sqrt(star * star - 1)

    def side(w, scale, const, sign):
        return 2 * scale * w * (const + sign * math.hypot(1, w))

    def group(w):
        return (1 + 2 * w * w) / math.hypot(1, w)

    angle = {}
    for f in [0, 7, 10, 14]:
        wo = monotone_root(lambda w: side(w, eo, -mo, 1), f, 0, 2)
        wp = monotone_root(lambda w: side(w, ei, mi, -1), f, 0, fold_w)
        wc = monotone_root(lambda w: side(w, ei, mi, 1), f, 0, 2)
        ox = vo - outer * group(wo)
        angle[str(f)] = [math.degrees(math.atan2(vi - inner * group(wp), ox)),
                         math.degrees(math.atan2(vi + inner * group(wc), ox))]

    n = 1 / math.expm1(10 / thermal_hz)
    a, b, d = math.sqrt(1 + n), math.sqrt(n), 0.5
    s = np.array([[a, 0, b, 0], [0, a, 0, -b], [b, 0, a, 0], [0, -b, 0, a]])
    supported = np.diag([d, d, 0, 0])
    si = np.linalg.inv(s)
    delta_in = si @ supported @ si.T
    delta_out = s @ delta_in @ s.T
    assert np.min(np.linalg.eigvalsh(delta_in)) > -1e-13
    assert np.max(abs(delta_out - supported)) < 1e-13
    dn = (delta_in[0, 0] + delta_in[1, 1] - delta_in[2, 2] - delta_in[3, 3]) / 2
    assert abs(dn - d) < 1e-13
    # Exact antiderivative: integral n(n+1) df = T_Hz * [n(low)-n(high)].
    low, high = 7, 14
    nlo, nhi = [1 / math.expm1(f / thermal_hz) for f in [low, high]]
    baseline = thermal_hz * (nlo - nhi)
    extra_reference_fraction = 0.05
    bound = h * high / (2 * nhi) * baseline * extra_reference_fraction
    x, w = np.polynomial.legendre.leggauss(32)
    fs = (high + low) / 2 + (high - low) / 2 * x
    occ = 1 / np.expm1(fs / thermal_hz)
    assert abs(float((high - low) / 2 * (w @ (occ * (occ + 1)))) - baseline) < 1e-12
    return {
        "published_pair_temperature_ratio": 0.124 / 0.125,
        "temperature_ratio_rectangle_one_printed_width": [0.118 / 0.126, 0.130 / 0.124],
        "gradient_temperature_over_h_Hz": thermal_hz,
        "negative_norm_local_homogeneous_fold_Hz": side(fold_w, ei, mi, -1),
        "dispersion_angles_partner_and_coprop_degrees": angle,
        "fixed_pairing_outgoing_increment_occupations": [d, 0],
        "incident_signed_increment_at_10Hz_in_quanta": float(dn),
        "ideal_band_covariance_integral_Hz": baseline,
        "uncorrelated_inlet_single_10Hz_upper_delta_n_at_5pct_covariance_excess":
            (1+n) * (math.sqrt(1+extra_reference_fraction) - 1),
        "uncorrelated_inlet_band_upper_delta_power_W_if_5pct_covariance_excess": bound,
        "correlated_inlet_example_extra_band_outgoing_power_W": h * d * (high**2-low**2)/2,
    }


def compare(expected, actual):
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            compare(expected[key], actual[key])
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-47)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    target = HERE / "independent_results.json"
    if args.check:
        compare(json.loads(target.read_text(encoding="utf-8")), data)
        print("2954 independent OK")
    else:
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
