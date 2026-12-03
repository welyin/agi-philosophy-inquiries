"""Two independently marked momentum shells test one scalar curvature response."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def signed_splitting(b, xi, coupling):
    return 1 + b*b + 4*xi - 2*coupling*(3+b*b)


def squared_frequency(b, xi, coupling, eps, order, odd):
    # Parity and translation by pi isolate one state of the unperturbed doublet.
    x = np.arange(256)*2*np.pi/256
    modes = np.arange(1, 2*order, 2)[:, None]
    angle = modes*x
    shape = np.sin(angle) if odd else np.cos(angle)
    grad = (np.cos(angle) if odd else -np.sin(angle))*modes
    harmonic = eps*np.cos(2*x)
    lapse = 1+harmonic
    a = lapse + 4*coupling*harmonic
    potential = (1+b*b)*lapse + 8*xi*harmonic
    weight = 1/lapse + 4*coupling*harmonic/lapse**2
    h = ((grad*a) @ grad.T + (shape*potential) @ shape.T)*2/len(x)
    w = (shape*weight) @ shape.T * 2/len(x)
    lower = np.linalg.cholesky(w)
    left = np.linalg.solve(lower, h)
    symmetric = np.linalg.solve(lower, left.T).T
    return np.linalg.eigvalsh((symmetric+symmetric.T)/2)[0]


def slope_error(b, xi, coupling, eps):
    # Rayleigh quotient plus a Temple bound in each odd-Fourier parity sector.
    t = 1+b*b
    free = 1+t
    amp = abs(eps)
    ax = abs(1+4*coupling)
    cx = abs(t+8*xi)
    slope = abs(signed_splitting(b, xi, coupling))
    d = amp/(1-amp) + 4*abs(coupling)*amp/(1-amp)**2
    weight_remainder = amp**2/(1-amp) + 4*abs(coupling)*amp**2*(2+amp)/(1-amp)**2
    quotient_error = (free*weight_remainder + slope*amp*d)/(1-d)
    deviation = slope*amp + quotient_error
    second_lower = (9*(1-ax*amp)+t-cx*amp)/(1+d)
    gap = second_lower-free-deviation
    assert gap > 0 and d < 1 and 1-ax*amp > 0
    residual = ((3*ax+cx)*amp + free*d + deviation*(1+d))/(1-d)
    return (quotient_error + residual**2/gap)/amp


def run():
    source = json.loads((HERE / CFG["original_mass_spectrum"]).read_bytes())
    shear = json.loads((HERE / CFG["same_light_output"]).read_bytes())
    transported = json.loads((HERE / "../1904/results.json").read_bytes())
    assert source["positive_masses_scalar_dirac"][0] == CFG["mass"] == 1
    assert CFG["initial_longitudinal_momentum"] == source["periodic_box_length_over_2pi"] == 1
    assert CFG["transverse_momenta"] == [0, shear["shear_end"]]
    assert shear["low_words"][1] == "112" and CFG["lapse_cosine_wavenumber"] == 2
    assert all(math.isclose(6*math.sqrt(2+b*b), energy, abs_tol=1e-9)
               for b, energy in zip(CFG["transverse_momenta"], transported["field_pair_energies_in_EKG"][::2]))
    eps = CFG["positive_lapse_amplitude"]
    xi = CFG["baseline_xi"]
    extra = CFG["competing_ricci_kinetic_coefficient"]
    rows = []
    for name, xi_val, c in [("curvature_mass", xi, 0), ("curvature_kinetic", xi+1.5*extra, extra)]:
        values = []
        for b in CFG["transverse_momenta"]:
            target = signed_splitting(b, xi_val, c)
            estimates = []
            for width in CFG["fourier_orders"]:
                even, odd = [squared_frequency(b, xi_val, c, eps, width, parity) for parity in (False, True)]
                estimates.append((even-odd)/(2*eps))
            error = slope_error(b, xi_val, c, eps)
            assert max(abs(v-target) for v in estimates) < error
            values.append(dict(b=b, limit=round(target, 9), numerical_at_positive_epsilon=round(estimates[-1], 7),
                               analytic_finite_window_abs_error_upper=math.ceil(error*1e8)/1e8))
        rows.append(dict(model=name, xi=round(xi_val, 9), ricci_kinetic=c, readings=values,
                         high_minus_low_limit=round(values[1]["limit"]-values[0]["limit"], 7)))
    assert rows[0]["readings"][0]["limit"] == rows[1]["readings"][0]["limit"]
    assert abs(rows[0]["high_minus_low_limit"]-rows[1]["high_minus_low_limit"]) > 1.5
    assert sum(row["analytic_finite_window_abs_error_upper"] for model in rows for row in model["readings"]) < .02
    return dict(epsilon=eps, models=rows, quantities="signed difference of squared frequencies / (2 epsilon)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = run()
    target_file = HERE / "results.json"
    if args.check:
        assert json.loads(target_file.read_bytes()) == output
    else:
        target_file.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("1905: two material shells, two curvature couplings and analytic finite-window bounds checked")
