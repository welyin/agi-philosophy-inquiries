"""Finite phase comparison with the radial material and initial constraints of round 2840."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def normalized_force(u, shift):
    return (1 - u) * (1 - 3 * u) + shift * u * (1 - u)**2


def energy(u, shift):
    return u * (1 - u)**2 / 2 + shift * u**2 * (6 - 8*u + 3*u*u) / 24


def short_release(step, shift, u):
    """Flat homogeneous probe witness. Geometry and instrument corrections have their own budget."""
    x = math.sqrt(u)
    velocity = 0.0
    count = 256
    dt = step / count
    def acceleration(y):
        return -y * normalized_force(y*y, shift)
    for _ in range(count):
        velocity += dt * acceleration(x) / 2
        x += dt * velocity
        velocity += dt * acceleration(x) / 2
    return x*x


def calculate():
    cfg = read("inputs.json")
    wall = read(cfg["wall"])
    result = read(cfg["wall_results"])
    k_eV = wall["wall_inverse_length_eV"]
    k = k_eV * 1e-9
    w = wall["scalar_radial_vev_GeV"]
    gn = wall["planck_energy_GeV"]**-2
    radius = wall["outer_support_radius_in_wall_widths"]
    u_high = 1 / (1 + math.exp(-2 * radius))
    assert u_high < cfg["late_step_start_u"] < cfg["late_step_end_u"] < 1
    assert math.isclose(k*w*w/4, result["wall_tension_GeV3"])
    for row in result["source_rows"]:
        u = row["u"]
        assert math.isclose(4*energy(u, 0), row["flat_limit_curvature_in_8piGk2w2"])
    step = cfg["clock_step_in_inverse_k"]
    u = cfg["central_u"]
    assert u == 0.5
    limits = cfg["conditional_operating_limits"]
    eps_u = limits["single_u_readout_error"]
    # Actual launch u0 also calibrated to nominal u within eps_u, independently of readout.
    err = ((2*eps_u / step**2 + limits["initial_abs_u_velocity_per_k"]/step
            + limits["abs_u_third_derivative_per_k_cubed"]*step/6) / u
           + eps_u / u + 4*eps_u)
    energy_error = (limits["abs_m0_squared_error_over_k_squared"] + 4*err)/12
    shell_radius = radius/k
    inner_radius = wall["flat_inner_radius_in_wall_widths"]/k
    grad_max = w*(2*k/(3*math.sqrt(3)) + 2/inner_radius)
    b1 = gn*math.pi*shell_radius**2*grad_max**2/2
    b5 = gn*math.pi*shell_radius**2*w*w*k*k*(2/27 + 1/24)
    bound = 2*b1 + 32*b5
    assert max(bound, b1 + 80*b5) < 1e-33
    wall_uncertainty = 0.0001  # hypothetical normalized spatial curvature halfwidth
    cases = []
    for shift in cfg["offsets"]:
        force = normalized_force(u, shift)
        released = short_release(step, shift, u)
        inferred_force = (u - released) / (u * step**2)
        assert abs(force - inferred_force) < err
        simpson = (1 + 4*force) / 12
        difference = energy(1, shift) - energy(0, shift)
        assert math.isclose(simpson, difference, abs_tol=1e-15)
        def wall_response(at):
            return 2*(energy(at, 1) - energy(at, 0))
        first, calibration = wall["points_u"]
        wall_gain = wall_response(calibration)
        inferred_h_error = (wall_uncertainty + 4*bound*calibration*(1-calibration)**2)/wall_gain
        cases.append({"shift": shift, "pole_squares_over_k_squared": [1, 4],
                      "midpoint_force_over_k_squared": force, "u_after_flat_release": released,
                      "finite_time_estimate_of_force": inferred_force,
                      "conditional_delta_v_over_k2w2": simpson,
                      "old_inner_spatial_curvature_flat_centers": [
                          4*energy(point,0)+shift*wall_response(point) for point in (first,calibration)],
                      "h_error_from_old_three_quarter_window": inferred_h_error,
                      "heldout_one_quarter_curvature_error_from_calibration":
                          inferred_h_error*wall_response(first)+4*bound*first*(1-first)**2,
                      "vacuum_scalar_curvature_difference_GeV2": 32*math.pi*gn*k*k*w*w*simpson,
                      "proper_flat_ball_potential_energy_GeV": 4*math.pi/3*(step/k)**3
                          * energy(u,shift)*w*w*k*k})
    assert abs(cases[1]["conditional_delta_v_over_k2w2"] - cases[0]["conditional_delta_v_over_k2w2"]) > 2*energy_error
    return {"cases": cases, "midpoint_force_error": err, "vacuum_energy_error_over_k2w2": energy_error,
            "uniform_wall_conformal_bound": bound,
            "three_quarter_relative_to_curvature_unit_halfwidth": wall_uncertainty,
            "continuous_old_wall_max_u_bound": u_high,
            "midpoint_proper_time_s": step/k_eV*6.582119569e-16,
            "flat_signal_radius_m": step/k_eV*1.973269804e-7,
            "times_old_read_duration": step/k_eV/wall["local_read_duration_eV_inverse"],
            "countermodel_curvature_difference_GeV2": 32*math.pi*gn*k*k*w*w
                *cfg["late_step_height_in_w_squared_k_squared"]}


def same(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(same(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=3e-10,abs_tol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    values = calculate()
    if parser.parse_args().check:
        assert same(values, read("results.json"))
        print("2913 old wall, release, vacuum differences and finite budgets passed")
    else:
        print(json.dumps(values, indent=2, allow_nan=False))
