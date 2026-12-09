"""Reconstruct an inclusive scalar-vertex norm from masses measured at three backgrounds."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "2898"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def strength(matrix):
    return np.vdot(matrix, matrix).real.item()


def width_checks(vacuum, vertex_eV, mass_GeV, vev_GeV):
    # The vacuum at x=1 is real symmetric. A phase i moves each negative
    # eigenvalue into the positive Takagi mass convention for the vertex.
    signed_masses, real_basis = np.linalg.eigh(vacuum)
    basis = real_basis.astype(complex)
    basis[:, signed_masses < 0] *= 1j
    masses = abs(signed_masses)
    np.testing.assert_allclose(basis.T @ vacuum @ basis, np.diag(masses), atol=3e-17)
    vertex = basis.T @ vertex_eV @ basis
    scalar = vertex.real**2
    pseudoscalar = vertex.imag**2
    ratio = masses * 1e-9 / mass_GeV
    z_plus = (ratio[:, None] + ratio)**2
    z_minus = (ratio[:, None] - ratio)**2
    # Compute the tiny kinematic loss directly. Ordinary subtraction from
    # the massless rate gives zero in binary64 for the present masses.
    log_plus = np.log1p(-z_plus)
    log_minus = np.log1p(-z_minus)
    scalar_loss = -np.expm1(1.5*log_plus + 0.5*log_minus)
    pseudoscalar_loss = -np.expm1(0.5*log_plus + 1.5*log_minus)
    norm = strength(vertex)
    weighted_loss = np.sum(scalar*scalar_loss + pseudoscalar*pseudoscalar_loss).item()
    upper_fraction = 8*max(ratio)**2
    assert 0 < weighted_loss < norm*upper_fraction
    factor = mass_GeV/(16*math.pi) * (1e-9/vev_GeV)**2
    return {
        "F_eV2": norm,
        "massless_width_GeV": norm*factor,
        "finite_mass_loss_GeV": weighted_loss*factor,
        "relative_loss": weighted_loss/norm,
        "relative_loss_upper": float(upper_fraction),
    }


def calculate():
    original = read(PREVIOUS / "inputs.json")
    masses = np.array(read(PREVIOUS / original["masses"])["light_neutral_masses_eV"])
    r = read(PREVIOUS / original["material"])["minimum_worst_majorana_fraction"]
    vev = read(PREVIOUS / original["old_width"])["vev_from_same_weak_scale_GeV"]
    mh = original["higgs_mass_GeV"]
    k = np.array([complex(*entry) for entry in original["sterile_response_witness"]])
    active = np.diag(r*masses)
    dirac = np.diag(math.sqrt(1-r*r)*masses)
    sterile = -active
    step = 0.05
    cross = 0.001 + 0.002j
    curve = np.zeros((3, 3), dtype=complex)
    curve[0, 2] = curve[2, 0] = 0.001j

    def slope(cross_indices):
        response = np.diag(-r*masses*k/2)
        a, b = cross_indices
        response[a, b] = response[b, a] = cross
        return response

    def matrix(index, response, cubic_units=0):
        u = step*index
        t = 1 + u
        bending = cubic_units*u*(1-index**2)*curve
        off = math.sqrt(t)*dirac
        return np.block([[t*active, off], [off.T, sterile+u*response+bending]])

    def derivative(response, cubic_units=0):
        return np.block([[2*active, dirac], [dirac.T, 2*(response+cubic_units*curve)]])

    def spectral_traces(response):
        values = []
        for index in (-1, 0, 1):
            # This route uses all six singular values, without assigning mass branches.
            singular = np.linalg.svd(matrix(index, response), compute_uv=False)
            values.append(math.fsum(float(value)**2 for value in singular))
        return values

    c12, c13 = slope((0, 1)), slope((0, 2))
    vacuum = matrix(0, c12).real
    direct = width_checks(vacuum, derivative(c12), mh, vev)
    alternate = width_checks(vacuum, derivative(c13), mh, vev)
    traces, alternate_traces = spectral_traces(c12), spectral_traces(c13)
    np.testing.assert_allclose(traces, alternate_traces, rtol=4e-15, atol=0)
    f_inferred = 2*math.fsum((traces[0], -2*traces[1], traces[2]))/step**2 + 2*strength(dirac)
    np.testing.assert_allclose(f_inferred, direct["F_eV2"], rtol=4e-12, atol=0)
    np.testing.assert_allclose(direct["F_eV2"], alternate["F_eV2"], rtol=2e-15, atol=0)
    width_difference = alternate["finite_mass_loss_GeV"] - direct["finite_mass_loss_GeV"]
    assert width_difference > 0
    curves = []
    for alternative in (1, 2):
        for index in (-1, 0, 1):
            np.testing.assert_array_equal(matrix(index, c12, alternative), matrix(index, c12))
        curves.append(width_checks(vacuum, derivative(c12, alternative), mh, vev))
    change = curves[1]["F_eV2"] - curves[0]["F_eV2"]
    np.testing.assert_allclose(change, 24*(0.001**2), rtol=5e-13, atol=0)
    return {
        "three_Q_eV2": traces,
        "affine_inferred_F_eV2": f_inferred,
        "cross_12": direct,
        "cross_13_same_total_trace": alternate,
        "true_width_of_12_minus_13_GeV": width_difference,
        "two_nonaffine_sample_identical": curves,
        "nonaffine_F_difference_eV2": change,
    }


def verify(got, saved):
    if isinstance(got, dict):
        assert got.keys() == saved.keys()
        for key in got:
            verify(got[key], saved[key])
    elif isinstance(got, list):
        assert len(got) == len(saved)
        for left, right in zip(got, saved):
            verify(left, right)
    else:
        np.testing.assert_allclose(got, saved, rtol=2e-11, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE / "independent_results.json"
    if args.check:
        verify(result, read(path))
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("2899 checked: three spectra, exact tangent, massive partial width, two alternatives")
