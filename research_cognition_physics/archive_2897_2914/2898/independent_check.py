"""Independent Takagi, kinematic, and inter-family variation checks for round 2898."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def squared_spectrum(matrix):
    return np.linalg.eigvalsh(matrix.conj().T @ matrix)


def calculate():
    cfg = read("inputs.json")
    r = read(cfg["material"])["minimum_worst_majorana_fraction"]
    masses = np.array(read(cfg["masses"])["light_neutral_masses_eV"])
    v = read(cfg["old_width"])["vev_from_same_weak_scale_GeV"]
    occupation = read(cfg["old_gate"])["rows"][1]["expected_mode_number"]
    mh = cfg["higgs_mass_GeV"]
    step = cfg["background_x_step"]
    slope_err = (cfg["squared_mass_operator_second_derivative_bound"] * step / 2
                 + 2 * cfg["mass_squared_error_over_vacuum_mass_squared"] / step)
    mix = math.sqrt(1 - r*r)
    vacuum = np.array([[r, mix], [mix, -r]])
    signs, basis = np.linalg.eigh(vacuum)
    basis = basis.astype(complex)
    basis[:, signs < 0] *= 1j
    np.testing.assert_allclose(basis.T @ vacuum @ basis, np.eye(2), atol=1e-14)

    def block(x, k):
        return np.array([[r*x*x, mix*x], [mix*x, -r*(1 + k*(x*x-1)/2)]])

    cases = {"A": np.zeros(3), "B": np.full(3, 2.0),
             "complex": [complex(*pair) for pair in cfg["sterile_response_witness"]]}
    output = {}
    length_x, length_y, length_z = cfg["box_lengths_over_inverse_higgs_mass"]
    volume = length_x * length_y * length_z
    parent = cfg["parent_y"] * math.tau / length_y
    jy, jz = cfg["daughter_yz"]
    long = jy * math.tau / length_y
    trans = jz * math.tau / length_z
    energy = math.hypot(1, parent)
    window = cfg["time_over_inverse_higgs_mass"]
    for label, slopes in cases.items():
        width = 0.0
        ticket = 0.0
        intervals = []
        for mass, k in zip(masses, slopes):
            deriv = np.array([[2*r, mix], [mix, -r*k]])
            vertex = basis.T @ deriv @ basis
            scalar = np.linalg.norm(vertex.real)**2
            pseudo = np.linalg.norm(vertex.imag)**2
            eigslopes = np.linalg.eigvalsh(vacuum @ deriv + deriv.conj().T @ vacuum)
            np.testing.assert_allclose(sum(eigslopes**2)/4, scalar, atol=2e-14)

            def total_strength(x, y):
                return 2+2*r*r+(-(x-2)*(y-2)+2*(x+y-4)-4*r*r)/(mix*mix)

            np.testing.assert_allclose(total_strength(*eigslopes), scalar+pseudo,
                                       atol=2e-14)
            estimated = (squared_spectrum(block(1+step, k))-1)/step
            assert np.max(abs(estimated-eigslopes)) < slope_err
            extrema = [total_strength(*pair) for pair in itertools.product(
                [estimated[0]-slope_err, estimated[0]+slope_err],
                [estimated[1]-slope_err, estimated[1]+slope_err])]
            assert min(extrema) <= scalar+pseudo <= max(extrema)
            intervals.append([min(extrema), max(extrema)])

            mu = mass*1e-9/mh
            beta = math.sqrt(1-4*mu*mu)
            coupling2 = (mass*1e-9/v)**2
            width += mh * coupling2 * (beta**3*scalar+beta*pseudo)/(16*math.pi)
            e1 = math.hypot(long, trans, mu)
            e2 = math.hypot(parent-long, trans, mu)
            invariant = (e1+e2)**2-parent**2
            phase = (e1+e2-energy)*window/2
            integral = window * (math.sin(phase)/phase if phase else 1)
            spin_trace = 2*((invariant-4*mu**2)*scalar+invariant*pseudo)
            ticket += occupation*coupling2*integral**2*spin_trace/(8*volume*energy*e1*e2)
        output[label] = {"width_GeV":width, "leading_ticket_per_start":ticket,
                         "strength_intervals":intervals}

    # A neutral off-diagonal sterile response survives all vacuum spectral tangents.
    kappa = 1e-4  # eV
    perturb = np.zeros((6, 6))
    perturb[1, 3] = perturb[3, 1] = kappa

    def full(x, addition):
        mat = np.zeros((6, 6), complex)
        for j, (mass, k) in enumerate(zip(masses, cases["complex"])):
            mat[2*j:2*j+2, 2*j:2*j+2] = mass*block(x, k)
        return mat + (x*x-1)*addition/2

    baseline = full(1, 0)
    correction = baseline.conj().T @ perturb + perturb.T @ baseline
    for j in range(3):
        idx = slice(2*j, 2*j+2)
        assert np.count_nonzero(correction[idx, idx]) == 0
    finite_delta = np.max(abs(squared_spectrum(full(1+step, perturb))
                              - squared_spectrum(full(1+step, 0)))/np.repeat(masses**2, 2))
    assert finite_delta < cfg["mass_squared_error_over_vacuum_mass_squared"]
    vertex_change = np.linalg.norm(perturb)**2
    assert math.isclose(vertex_change, 2*kappa*kappa, rel_tol=1e-14)
    output["mixed_family_control"] = {"kappa_eV":kappa, "added_trace_eV2":vertex_change,
                                      "max_finite_squared_mass_shift_normalized":finite_delta}
    return output


def check_tree(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            check_tree(actual[key], expected[key])
    else:
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        check_tree(result, read("independent_results.json"))
        main = read("results.json")["cases"]
        for key in ("A", "B", "complex"):
            for current, previous in (("width_GeV","neutral_width_GeV"),
                                      ("leading_ticket_per_start","inclusive_tag_leading")):
                np.testing.assert_allclose(result[key][current], main[key][previous],
                                           rtol=2e-12, atol=0)
        print("2898 independent checks passed")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
