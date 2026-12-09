"""External gravitational clock ratios and one physical realization test for the autonomous rotor."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def material(cfg):
    directory = (HERE / cfg["reference_source_round"]).resolve()
    spec = importlib.util.spec_from_file_location("round3083", directory / "check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = json.loads((directory / "inputs.json").read_text(encoding="utf8"))
    hop, rotor, ports = module.operators(old)
    energies, vectors = np.linalg.eigh(hop + np.diag(rotor))
    initial_coefficients = vectors.conj().T[:, ports]
    def probabilities(x):
        state = (vectors*np.exp(-1j*energies*x)) @ initial_coefficients
        return (abs(state.reshape(4, -1, len(ports)))**2).sum(axis=1).T
    return probabilities


def pair_point_kernel(ratio, direction, relative, fraction):
    # In units of G * reduced_mass / a. Each COM is constructed branch by branch.
    observer = ratio * np.array(direction)
    cargo_position = (1-fraction)*relative
    support_position = -fraction*relative
    return -(1/((1-fraction)*np.linalg.norm(observer-cargo_position, axis=1))
             + 1/(fraction*np.linalg.norm(observer-support_position, axis=1)))


def kernel_difference(ratio, angle, relative, fraction):
    direction = [math.cos(angle), math.sin(angle), 0.]
    weights = np.array([1, -1, -1, 1])/25
    actual = float(weights @ pair_point_kernel(ratio, direction, relative, fraction))
    # Independent legendre expansion; terms above order 26 are negligible for R/a>=5.
    u, v = direction[:2]
    series = 0.
    for ell in range(2, 27, 2):
        p = np.polynomial.legendre.Legendre.basis(ell)
        paired_moment = (1-fraction)**(ell-1) + fraction**(ell-1)
        series -= 2*paired_moment*(p(u)-p(v))/(25*ratio**(ell+1))
    np.testing.assert_allclose(actual, series, atol=4e-15)
    return actual


def run(cfg):
    prob = material(cfg)
    half = 9*math.pi/4
    mid = prob(half)
    exact = np.array([[.25]*4, [.29,.21,.21,.29], [.29,.21,.21,.29]])
    np.testing.assert_allclose(mid, exact, atol=1e-13)
    np.testing.assert_allclose(prob(2*half), [[0,0,0,1]]*3, atol=1e-13)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    width = cfg["half_width_in_Jt_over_hbar"]
    integrated = sum(w*prob(half+width*x)/2 for x,w in zip(nodes, weights))
    delta = integrated[1]-integrated[0]
    np.testing.assert_allclose(delta, delta[0]*np.array([1,-1,-1,1]), atol=1e-13)
    rel = np.array(cfg["relative_position_in_a"], dtype=float)
    f = cfg["mass_fraction_cargo"]
    # The branch COM vanishes and each sector average separation also vanishes at mid-time.
    np.testing.assert_allclose((1-f)*(-f*rel)+f*(1-f)*rel, 0., atol=1e-15)
    np.testing.assert_allclose(mid@rel, 0., atol=1e-14)
    covariance_delta = (rel.T*(mid[1]-mid[0])) @ rel
    np.testing.assert_allclose(covariance_delta, np.diag([.08,-.08,0]), atol=1e-13)
    rows = []
    for radius in cfg["R_over_a"]:
        clock = [kernel_difference(radius, math.radians(deg), rel, f) for deg in cfg["clock_angles_deg"]]
        np.testing.assert_allclose(clock[0], -clock[-1], atol=3e-15)
        polar_null = np.array([1,-1,-1,1]) @ pair_point_kernel(radius, [0,0,1], rel, f)/25
        np.testing.assert_allclose([clock[2], polar_null], 0., atol=3e-15)
        axial = clock[0]-clock[-1]
        rows.append({"R_over_a": radius, "orthogonal_difference_per_G_reduced_mass_over_a": axial,
                     "three_clock_30_minus_90_over_0_minus_90": (clock[1]-clock[-1])/axial,
                     "finite_over_quadrupole": axial/(-6/(25*radius**3))})
    # Exact position sum-rule contribution in the zero-label lowest-eigenvalue sector.
    diamond = np.zeros((4,4))
    for a,b in [(0,1),(0,2),(1,3),(2,3)]:
        diamond[a,b] = diamond[b,a] = 1
    e, v = np.linalg.eigh(diamond)
    dipole = v.T @ (rel[:,0]*v[:,0])
    oscillator_strength = float(((e-e[0])*abs(dipole)**2).sum())
    np.testing.assert_allclose(oscillator_strength, 1.)
    gravity, c, planck = cfg["G_SI"], cfg["c_m_s"], cfg["h_J_s"]
    hbar = planck/(2*math.pi)
    examples = {}
    for name in ("formal_mass_scale", "microscopic_scale"):
        params = cfg[name]
        mass, length, frequency = params["cargo_kg"], params["a_m"], params["J_over_h_Hz"]
        reduced, j = (1-f)*mass, planck*frequency
        radius = cfg["R_over_a"][0]*length
        clock = gravity*reduced/(length*c*c)*rows[0]["orthogonal_difference_per_G_reduced_mass_over_a"]
        sum_rule_ratio = 2*reduced*j*length**2/hbar**2
        bound = 4*gravity*hbar**2/(25*j*c**2*radius**3*(1-(length/radius)**2))
        if sum_rule_ratio <= 1:
            assert abs(clock) <= bound
        examples[name] = {"orthogonal_clock_fraction_at_5a": clock,
                          "required_over_available_ground_state_oscillator_strength": sum_rule_ratio,
                          "ground_sector_upper_bound_clock_fraction": bound,
                          "maximum_ground_sector_J_over_h_Hz": frequency/sum_rule_ratio,
                          "finite_ratio_clock_to_published_clock_precision": abs(clock)/cfg["clock_published_comparison_fraction"],
                          "diameter_light_time_over_transfer_duration": (2*radius/c)/(9/(4*frequency))}
    return {"source_weights_zero_and_nonzero_mid": exact[:2].tolist(),
            "finite_window_amplitude_over_midpoint": 25*float(delta[0]),
            "difference_second_moment_over_reduced_mass_a2": [0.08,-0.08,0],
            "angular_and_radial_tests": rows,
            "orthogonal_difference_at_10a_over_5a": rows[1]["orthogonal_difference_per_G_reduced_mass_over_a"]/rows[0]["orthogonal_difference_per_G_reduced_mass_over_a"],
            "zero_label_ground_dipole_weight_in_J_a2": oscillator_strength,
            "examples": examples}


def verify(value, saved):
    if isinstance(value, dict):
        assert value.keys() == saved.keys()
        for key in value:
            verify(value[key], saved[key])
    elif isinstance(value, list):
        assert len(value) == len(saved)
        for item, old in zip(value, saved):
            verify(item, old)
    else:
        assert math.isclose(value, saved, rel_tol=2e-11, abs_tol=1e-90), (value,saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    if args.check:
        verify(data, json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3085 source, geometry and sum-rule checks passed")
    else:
        print(json.dumps(data, indent=2))
