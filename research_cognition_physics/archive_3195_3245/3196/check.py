"""Two dispersion integrals with one measured two-pion spectrum."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def muon_kernel(s, mass):
    nodes, weights = leggauss(64)
    x = (nodes + 1) / 2
    return np.sum(weights * x*x*(1-x)
                  / (x*x + np.asarray(s)[..., None]*(1-x)/mass**2), axis=-1) / 2


def integration_weights(s, kernel, linear_in_energy=False):
    # Integrate each linear interpolation basis against the exact kernel.
    nodes, weights = leggauss(20)
    u = (nodes + 1) / 2
    lower, upper = s[:-1, None], s[1:, None]
    point = lower + (upper-lower)*u
    fraction = (np.sqrt(point)-np.sqrt(lower))/(np.sqrt(upper)-np.sqrt(lower)) if linear_in_energy else u
    measure = (upper-lower) * weights * kernel(point) / 2
    output = np.zeros_like(s)
    output[:-1] += np.sum(measure*(1-fraction), axis=1)
    output[1:] += np.sum(measure*fraction, axis=1)
    return output


def calculate(inputs):
    energy, cross_section, error = np.array(inputs["rows"]).T
    s = (energy / 1000)**2
    assert len(s) == 43 and np.all(np.diff(s) > 0) and np.all(cross_section > 0)
    a, b = inputs["OPAL_q_squared_GeV2"]
    alpha = 1 / inputs["alpha_inverse"]
    m = inputs["muon_mass_GeV"]
    conv = inputs["nb_per_GeV_minus2"]
    def running_kernel(s):
        return s*(b-a) / ((s+a)*(s+b)) / (4*np.pi**2*alpha)
    def anomaly_kernel(s):
        return muon_kernel(s, m) / (4*np.pi**3)
    outputs = {}
    for label, kernel, unit in (("delta_alpha_in_1e_minus5", running_kernel, 1e-5),
                                ("amu_in_1e_minus10", anomaly_kernel, 1e-10)):
        w = integration_weights(s, kernel) / (conv*unit)
        estimate = float(w @ cross_section)
        err_stat = float(np.linalg.norm(w*error))
        w_energy = integration_weights(s, kernel, True) / (conv*unit)
        outputs[label] = {"window": round(estimate, 7),
                          "stat_if_uncorrelated": round(err_stat, 7),
                          "syst_common_scale": round(estimate*inputs["relative_systematic"], 7),
                          "linear_in_energy_minus_linear_in_s": round(float((w_energy-w)@cross_section), 7)}
    # Ratio of kernels is increasing on the selected window, s < sqrt(ab).
    assert s[-1] < np.sqrt(a*b)
    ratios = running_kernel(s) / anomaly_kernel(s)
    assert np.all(np.diff(ratios)>0)
    mu = outputs["amu_in_1e_minus10"]["window"] * 1e-10
    lower, upper = mu*ratios[[0,-1]] / 1e-5
    measured = outputs["delta_alpha_in_1e_minus5"]["window"]
    assert lower < measured < upper
    opal = inputs["OPAL_hadronic_difference_in_1e_minus5"]
    # Pointlike charged scalar, tree-level final-state cross section (no FSR).
    nodes, weights = leggauss(128)
    x = s[0] + (s[-1] - s[0])*(nodes + 1)/2
    pointlike = np.pi*alpha**2/(3*x) * (1-4*inputs["pion_mass_GeV"]**2/x)**1.5
    pointlike_running = (s[-1]-s[0])/2 * (weights @ (running_kernel(x)*pointlike)) / 1e-5
    outputs.update({"moment_only_bounds_in_1e_minus5": [round(lower,7),round(upper,7)],
                    "tree_point_pion_same_window_in_1e_minus5": round(pointlike_running,7),
                    "measured_window_over_point_pion":round(measured/pointlike_running,6),
                    "OPAL_central_minus_this_window_in_1e_minus5": round(opal-measured,7),
                    "OPAL_quadrature_width_in_1e_minus5":
                    round(float(np.linalg.norm(inputs["OPAL_errors_in_1e_minus5"])),7)})
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate(json.loads((HERE / "inputs.json").read_bytes()))
    if args.check:
        assert results == json.loads((HERE / "results.json").read_bytes())
    else:
        print(json.dumps(results, indent=2))
