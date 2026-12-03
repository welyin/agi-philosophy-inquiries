"""Reproduce the angular identifiability, four-cell ratios and separate BESIII fits."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def coefficients(a, b, d, phase_deg):
    k = math.sqrt(1 - a * a)
    phase = math.radians(phase_deg)
    return np.array([b*d, k*b*d*math.cos(phase), k*b*math.sin(phase), k*d*math.sin(phase)])


def angular_basis(a, x, u, v):
    t = x * np.sqrt(1 - x*x)
    return np.column_stack((
        (1-x*x)*(u[:, 0]*v[:, 0] - a*u[:, 1]*v[:, 1]) + (x*x+a)*u[:, 2]*v[:, 2],
        t*(u[:, 0]*v[:, 2] + u[:, 2]*v[:, 0]),
        t*u[:, 1], t*v[:, 1],
    ))


def contrast(a, b, phase_deg):
    return b * math.sqrt(1-a*a) * math.sin(math.radians(phase_deg)) / (2*(3+a))


def integrated_probabilities(a, b, phase_deg):
    # Integrate both polar production hemispheres separately. Within an outgoing
    # hemisphere the mean y is +/-1/2 and its uniform solid-angle fraction is 1/2.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    angle = (nodes + 1)*math.pi/4
    weights = weights * (math.pi/4)*np.cos(angle)
    x = np.sin(angle)
    l = b * math.sqrt(1-a*a)*math.sin(math.radians(phase_deg))
    normalisation = 2*(1+a/3)
    return np.array([
        np.sum(weights*(1+a*x*x + f*g*l*x*np.cos(angle)/2))/(2*normalisation)
        for f, g in itertools.product((1, -1), repeat=2)
    ])


def rounded(values):
    return [round(float(item), 10) for item in values]


def mode_results(fit):
    central, widths = np.array(fit["central"]), np.array(fit["stat"])
    a = contrast(*central)
    corners = [contrast(*(central+widths*np.array(signs))) for signs in itertools.product((-1,1), repeat=3)]
    cells = np.array([1+a, 1-a, 1-a, 1+a])/4
    assert np.allclose(cells, integrated_probabilities(*central), atol=2e-14, rtol=0)
    ratio = cells[0]*cells[3]/(cells[1]*cells[2])
    return {"contrast": round(a, 10), "acceptance_cross_ratio": round(float(ratio), 10),
            "four_probabilities_pp_pm_mp_mm": rounded(cells),
            "contrast_one_marginal_stat_width_box_not_CI": rounded([min(corners), max(corners)])}


def verify_fiber(a, b, d, phase):
    rng = np.random.default_rng(2380)
    x = rng.uniform(-1, 1, 480)
    u, v = (rng.normal(size=(len(x), 3)) for _ in range(2))
    u /= np.linalg.norm(u, axis=1)[:, None]
    v /= np.linalg.norm(v, axis=1)[:, None]
    basis = angular_basis(a, x, u, v)
    c = coefficients(a, b, d, phase)
    k = math.sqrt(1-a*a)
    mirror = coefficients(a, -b, -d, -phase)
    assert np.array_equal(c, mirror)
    proba = 1+a*x*x + basis@c
    assert np.min(proba) > 0
    fitted, _, rank, _ = np.linalg.lstsq(basis, proba-(1+a*x*x), rcond=None)
    assert rank == 4 and np.allclose(fitted, c, atol=1e-13, rtol=0)
    product, interference, left, right = fitted
    cosine = interference/(k*product)
    sine_sq = left*right/(k*k*product)
    assert abs(cosine*cosine + sine_sq - 1) < 2e-13
    roots = []
    for sine in (math.sqrt(sine_sq), -math.sqrt(sine_sq)):
        roots.append(rounded([left/(k*sine), right/(k*sine), math.degrees(math.atan2(sine, cosine))]))
    assert np.allclose(roots[0], [b, d, phase], atol=1e-8)
    assert np.allclose(roots[1], [-b, -d, -phase], atol=1e-8)
    assert np.allclose(coefficients(a, .75, -.60, 0), coefficients(a, .50, -.90, 0))
    return {"rank_for_fixed_production_shape": int(rank), "coefficients_B_C_L_Lbar": rounded(c),
            "two_solutions_b_d_phase_degrees": roots}


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    fits = data["table_A1_statistical_only"]
    a, b, phase = fits["combined"]["central"]
    d, d0 = [data["table_I_combined"][key][0] for key in ("anti_charged", "anti_neutral")]
    modes = {label: mode_results(fit) for label, fit in fits.items()}
    baseline = modes["combined"]["contrast"]
    # A perfectly factorized exposure can be arbitrary across each sign.
    gains = np.outer([.4, .8], [.5, .9])
    observed = gains * np.array(modes["combined"]["four_probabilities_pp_pm_mp_mm"]).reshape(2, 2)
    check_ratio = observed[0,0]*observed[1,1]/(observed[0,1]*observed[1,0])
    assert abs(check_ratio-modes["combined"]["acceptance_cross_ratio"]) < 2e-8
    assert abs((b+d)/(b-d) - data["table_I_combined"]["CP"][0]) < .0011
    assert abs(d0/d - data["table_I_combined"]["anti_ratio"][0]) < .0011
    return {"round": 2380, "combined_charged_fiber": verify_fiber(a, b, d, phase),
            "shared_proton_arm": modes, "combined_antiproton_contrast": round(contrast(a, d, phase), 10),
            "combined_antineutron_contrast": round(contrast(a, d0, phase), 10),
            "mode_II_minus_I_contrast": round(modes["neutral_II"]["contrast"]-modes["charged_I"]["contrast"], 10),
            "relative_cell_efficiency_error_to_fake_combined_proton_contrast_from_zero": baseline,
            "CP_from_rounded_fit": round((b+d)/(b-d), 10), "anti_neutral_to_charged": round(d0/d, 10)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("Stored results differ from recomputation")
    else:
        with path.open("xb") as dest:
            dest.write(payload)
    print("2380 PASS " + hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
