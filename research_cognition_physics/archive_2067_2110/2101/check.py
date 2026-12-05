"""Charged Xi cascade. Published slopes, angular moment closure and a partner test."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
IDENTITY = np.eye(2)


def rounded(value):
    return round(float(value), 10) + 0.0


def slope_holdout(channel, experiment):
    a, da, sa = channel["xi"]
    b, db, sb = channel["lambda"]
    central = a * b
    stat = math.sqrt((b * da)**2 + (a * db)**2
                     + 2 * a * b * da * db * channel["corr_xi_lambda_fit"])
    syst_budget = abs(b) * sa + abs(a) * sb + sa * sb
    data, error = experiment
    return {"predicted_product": rounded(central), "fit_linear_stat_sd": rounded(stat),
            "bounded_syst_shift_one_quoted_width_each": rounded(syst_budget),
            "print_measurement": data, "print_error": error,
            "measurement_minus_predicted": rounded(data - central),
            "conditional_forward_hemisphere_rate": rounded(0.5 + central/4)}


def sphere_rule():
    """Positive quadrature on the sphere exact through degree five."""
    for axis in np.eye(3):
        for sign in (-1, 1):
            yield sign * axis, 1/15
    for xyz in itertools.product((-1, 1), repeat=3):
        yield np.array(xyz)/math.sqrt(3), 3/40


def angular_check(alpha, beta, gamma, analyzer, polarization, overlap):
    e = np.array([0., 0., 1.])
    source = (IDENTITY + polarization * SIGMA[2])/2
    s_wave = math.sqrt((1 + gamma)/2)
    p_wave = (alpha + 1j * beta)/(2 * s_wave)
    moments = np.zeros(5)
    total, bell = 0., 0.
    for n, wn in sphere_rule():
        axis = np.einsum("i,ijk->jk", n, SIGMA)
        decay = s_wave * IDENTITY + p_wave * axis
        rho = decay @ source @ decay.conj().T
        rho = ((1 + overlap) * rho + (1 - overlap) * axis @ rho @ axis)/2
        # Choi overlap for a full-sphere direction-forgetting channel.
        bell += wn * ((1 + overlap) * abs(np.trace(decay))**2
                      + (1 - overlap) * abs(np.trace(axis @ decay))**2)/8
        z = n @ e
        for m, wm in sphere_rule():
            effect = IDENTITY + analyzer * np.einsum("i,ijk->jk", m, SIGMA)
            weight = wn * wm * np.trace(effect @ rho).real
            assert weight >= 0
            h = n @ m
            scores = [3*z, 3*h, 9*z*h, 4.5*np.cross(e, n) @ m, 4.5*(e-z*n) @ m]
            moments += weight * np.array(scores)
            total += weight
    u, d, ell, b, c = moments
    expected = [alpha*polarization, alpha*analyzer, analyzer*polarization,
                analyzer*polarization*overlap*beta, analyzer*polarization*overlap*gamma]
    np.testing.assert_allclose(moments, expected, atol=2e-13)
    assert abs(total-1) < 1e-12 and abs(bell-(1+overlap*gamma)/2) < 1e-12
    residual = ell**2 - ell*u*d - b**2 - c**2
    assert abs(residual - ell**2*(1-alpha**2)*(1-overlap**2)) < 1e-12
    return {"moments_U_D_L_B_C": list(map(rounded, moments)),
            "normalization_free_transverse_radius": rounded(math.hypot(b, c)/abs(ell)),
            "closure_residual": rounded(residual),
            "direction_forgotten_Bell_overlap": rounded(bell)}


def run(cfg):
    bes, e756 = cfg["besiii"], cfg["e756"]
    hyper = cfg["hypercp"]
    channel = bes["particle"]
    alpha, analyzer = channel["xi"][0], channel["lambda"][0]
    phi, dp, sp = channel["phi_rad"]
    radius = math.sqrt(1-alpha**2)
    beta, gamma = radius*math.sin(phi), radius*math.cos(phi)
    p0, p1 = cfg["prospective"]["cos_production_bin"]
    production_alpha = bes["production_alpha"]
    # Axis convention chosen to give positive P in the registered forward bin.
    numerator = ((1-p0*p0)**1.5 - (1-p1*p1)**1.5)/3
    denominator = p1-p0 + production_alpha*(p1**3 - p0**3)/3
    polarized = (math.sqrt(1-production_alpha**2)*math.sin(bes["production_phase_rad"])
                 * numerator/denominator)
    bdeg, sdeg, tdeg = hyper["inclusive_phi_deg"]
    diff_rad = phi - math.radians(bdeg)
    independent_scale = math.hypot(dp, sp, math.radians(sdeg), math.radians(tdeg))
    rows = []
    for p, x, dx, y, dy in hyper["rows"]:
        pred = y * math.tan(phi)
        rows.append({"p_GeV_c": p, "Y_input": y, "X_prediction": rounded(pred),
                     "X_data": x, "X_stat_sd": dx, "X_minus_prediction": rounded(x-pred)})
    true_lower_y = rows[-1]["Y_input"] - cfg["prospective"]["absolute_total_error_example_last_gamma_slope"]
    return {
        "e756_external_holdouts": {key: slope_holdout(bes[key], e756[key])
                                   for key in ("particle", "antiparticle")},
        "hypercp_transverse_holdouts": rows,
        "inclusive_angle_difference_rad": rounded(diff_rad),
        "inclusive_scale_if_independent_gaussian_errors": rounded(independent_scale),
        "inclusive_difference_over_that_scale": rounded(diff_rad/independent_scale),
        "conditional_F_lower_example_last_bin": rounded((1 + 4*true_lower_y/math.pi)/2),
        "pure_wave": {"alpha": alpha, "beta": rounded(beta), "gamma": rounded(gamma)},
        "angular_bin": {"predicted_parent_polarization": rounded(polarized),
                        "fraction_of_all_directions_before_acceptance":
                            rounded(denominator/(2+2*production_alpha/3))},
        "same_longitudinal_slopes_phase_different_transfer": {
            str(g): angular_check(alpha,beta,gamma,analyzer,polarized,g)
            for g in cfg["prospective"]["relative_environment_overlap"]}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = run(json.loads((HERE/"inputs.json").read_bytes()))
    raw = (json.dumps(results, indent=2) + "\n").encode()
    path = HERE/"results.json"
    if args.check:
        if raw != path.read_bytes():
            raise SystemExit("charged cascade results differ")
    else:
        path.write_bytes(raw)
    print("2101 charged Xi cascades and spin-transfer closure", hashlib.sha256(raw).hexdigest()[:12])
