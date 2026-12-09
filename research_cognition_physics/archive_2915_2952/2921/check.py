"""A directional one-quantum stroke in the previously specified finite tidal source."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def endpoint(radius, angular, gm, half_width, omega):
    strength = angular * gm / (5 * radius**3 * (1 - half_width**2)**2)
    transverse = math.sqrt(omega**2 + strength)
    axial = math.sqrt(omega**2 - 2 * strength)
    gap = 3 * strength / (transverse + axial)
    lapse = 1 - gm * math.atanh(half_width) / (half_width * radius)
    return strength, gap, lapse * gap


def population(beta, gap):
    return 1 / (1 + math.exp(beta * gap))


def trajectory_means(p, q, e0, e1):
    # Z is returned on the previous, independently prepared stationary cycle,
    # X comes from the hot ticket, Y from the current cold ticket.
    weights = [0., 0., 0.]
    probability = [0., 0., 0.]
    for z, x, y in product((0, 1), repeat=3):
        prob = (q if z else 1-q) * (p if x else 1-p) * (q if y else 1-q)
        w = (e0 - e1) * (x - y)
        qc = e1 * (x - y)
        qh = e0 * (x - z)
        assert abs(qh - qc - w - e0 * (y-z)) < 2e-17
        for i, item in enumerate((w, qc, qh)):
            weights[i] += prob * item
        probability[x-y+1] += prob
    return weights, probability


def check_values(new, old):
    if isinstance(new, dict):
        assert new.keys() == old.keys()
        for key in new:
            check_values(new[key], old[key])
    elif isinstance(new, list):
        assert len(new) == len(old)
        for left, right in zip(new, old):
            check_values(left, right)
    else:
        assert math.isclose(new, old, rel_tol=2e-11, abs_tol=3e-16), (new, old)


def run():
    cfg = read("inputs.json")
    shell, clock = read(cfg["shell"]), read(cfg["clock"])
    w = clock["omega"][cfg["constitutive_branch"]]
    gm = shell["G"] * shell["shell_mass"]
    half = shell["radial_fractional_half_thickness"]
    betas = cfg["hot_inverse_temperature"], cfg["cold_inverse_temperature"]
    template = [endpoint(r, 1., gm, half, w) for r in shell["radii"]]
    # Leading coefficients of proper and common-time gaps in density anisotropy.
    proper = [1.5*t/w for t, _, _ in template]
    station = [p * k / d for p, (_,d,k) in zip(proper, template)]
    work_slope = station[0] - station[1]
    bias_slope = (betas[1] * proper[1] - betas[0] * proper[0]) / 4
    rows = []
    for angular in cfg["anisotropies"]:
        start, end = [endpoint(r, angular, gm, half, w) for r in shell["radii"]]
        p, q = (population(beta, ep[1]) for beta, ep in zip(betas, (start, end)))
        means, law = trajectory_means(p, q, start[2], end[2])
        split = start[2] - end[2]
        assert abs(means[0] - split * (p-q)) < 4e-17
        rows.append({"anisotropy":angular, "proper_gaps":[start[1], end[1]],
                     "common_time_gaps":[start[2], end[2]], "hot_and_cold_p":[p,q],
                     "resolved_forward_work":split, "mean_output_work":means[0],
                     "cold_heat_received":means[1], "hot_heat_supplied":means[2],
                     "work_sign_minus_zero_plus":law})
    trial = next(row for row in rows if row["anisotropy"] == cfg["heldout_anisotropy"])
    gap_error = cfg["proper_gap_error"]
    dbeta = cfg["inverse_temperature_error"]
    probs = [(beta*gap_error+(d+gap_error)*dbeta)/4+cfg["mean_label_error_per_contact"]
             for beta,d in zip(betas,trial["proper_gaps"])]
    station_errors = [gap_error+cfg["lapse_error"]*(d+gap_error)
                      for d in trial["proper_gaps"]]
    upper_bias = sum(probs) + cfg["signed_label_sampling_halfwidth"]
    work_err = sum(station_errors) + trial["resolved_forward_work"]*upper_bias + cfg["radial_cycle_additive_error"]
    bath_err = station_errors[1] + trial["common_time_gaps"][1]*upper_bias + cfg["bath_mean_additive_error"]
    assert work_err < trial["mean_output_work"] / 12 and bath_err < trial["cold_heat_received"] / 20
    # Binomial cumulative bounds for sign and each separately inspected marginal;
    # signs lie in [-1,1]. The work meter still needs its own bias/noise certificate.
    trials = math.ceil(2*math.log(2*cfg["sacrificial_menus"]/cfg["family_failure"])
                       /cfg["signed_label_sampling_halfwidth"]**2)
    width = shell["gaussian_cutoff_start"]
    mass = clock["reduced_mass"]
    min_frequency = math.sqrt(w*w-2*template[0][0])
    p0 = 6 * math.exp(-mass*min_frequency*width**2/3)
    p_odd = math.sqrt(3*p0)
    wall = p_odd / (2*mass*(shell["relative_radius_wall"]-width)**2*(1-p_odd))
    assert wall < 1e-16
    return {"rows":rows,"small_anisotropy_resolved_work_slope":work_slope,
            "small_anisotropy_thermal_bias_slope":bias_slope,
            "small_anisotropy_mean_work_quadratic":work_slope*bias_slope,
            "heldout_work_halfwidth":work_err,"heldout_cold_heat_halfwidth":bath_err,
            "finite_label_trials_per_menu":trials,"odd_ground_wall_energy_upper":wall}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    values = run()
    path = HERE / "results.json"
    if check:
        check_values(values, json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
