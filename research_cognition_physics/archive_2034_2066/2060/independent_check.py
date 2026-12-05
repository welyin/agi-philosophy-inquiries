"""Cross-site high-state rubidium comparison and a cloud-width control."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def log_box(center, half_width, multiplier):
    def log_ratio(value):
        return 2e10 * math.atanh(value * 0.5e-10)
    return [log_ratio(center - half_width * multiplier), log_ratio(center + half_width * multiplier)]


def calculate():
    records = json.loads((HERE / "inputs.json").read_bytes())
    ll, lh, hl, hh = [log_box(*point, 2) for point in records["eta_central_halfwidth"]]
    bragg = log_box(*records["bragg_87_low_minus_high"], 2)
    b = [max(lh[0] - ll[1], bragg[0]), min(lh[1] - ll[0], bragg[1])]
    # Both signs are retained, so the transferred bound is also independent of phase convention.
    max_high = (abs(1.6) + 2 * (1.8 + 3.4)) / 100
    limited = log_box(0, max_high, 1)
    common = [max(hh[0], limited[0]), min(hh[1], limited[1])]
    kappa = [common[0] - hl[1] - b[1], common[1] - hl[0] - b[0]]
    assert np.allclose(kappa, [-12.12, 15.32])

    time = 1.910 / 2
    gradient = 3e-6  # illustrative local acceleration gradient, s^-2
    x = math.sqrt(gradient) * time
    c1, c2 = math.cosh(x), math.cosh(2*x)
    s1, s2 = math.sinh(x)/math.sqrt(gradient), math.sinh(2*x)/math.sqrt(gradient)
    assert abs(1 - 2*c1*c1 + c2) < 5e-15
    assert abs(-2*c1*s1 + s2) < 5e-15
    gain = 4 * math.sinh(x/2)**2 / gradient
    curvature = 1e-3  # prospective independently switchable curvature, m^-1 s^-2
    position_variance_difference = (200e-6)**2 - (100e-6)**2
    velocity_variance_difference = (80e-6)**2 - (60e-6)**2
    response = curvature / 2 * (position_variance_difference +
                                7/6 * time**2 * velocity_variance_difference)
    # Direct quadrature of the two pulse intervals; midpoint kinks are split explicitly.
    nodes, weights = np.polynomial.legendre.leggauss(5)
    integral = 0.
    for start in [0, time]:
        t = start + (nodes + 1) * time / 2
        sensitivity = np.minimum(t, 2*time - t)
        integral += np.dot(weights, sensitivity * (position_variance_difference +
                                                  t*t*velocity_variance_difference)) * time/2
    assert math.isclose(curvature / 2 * integral / time**2, response, rel_tol=1e-13)
    return {"stanford_high_states_eta_stat_sys_in_1e_minus_12": [1.6, 1.8, 3.4],
            "conservative_two_width_high_state_HH_in_1e_minus_10": common,
            "conditional_joint_kappa_in_1e_minus_10": kappa,
            "seconds_half_pulse_spacing": time,
            "illustrative_constant_gradient_compensation_middle_pulse_ratio": c1,
            "compensated_acceleration_gain_s2": gain,
            "illustrative_uncompensated_65um_gradient_over_g": 65e-6*gradient/9.80665,
            "prospective_cloud_width_false_eta": response/9.80665,
            "prospective_curvature_m_inverse_s_inverse_squared": curvature}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record = calculate()
    for key, value in record.items():
        if isinstance(value, list):
            record[key] = [float(f"{v:.12g}") for v in value]
        else:
            record[key] = float(f"{value:.12g}")
    data = (json.dumps(record, indent=2) + "\n").encode()
    result = HERE / "independent_results.json"
    if args.check:
        assert json.loads(result.read_bytes()) == json.loads(data)
    else:
        result.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
