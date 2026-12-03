"""Dipole null stress, finite-window holdout, extended-source gain and focusing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def sig(number):
    return float(f"{number:.10g}")


def check_real_fields():
    # Independent Maxwell momentum flux, not the transverse square used in the result.
    rng = np.random.default_rng(2353)
    for r in (0.7, 1.5, 3.0, 7.0):
        for _ in range(24):
            direction, p, dp, ddp = rng.normal(size=(4, 3))
            n = direction / np.linalg.norm(direction)
            nn = np.outer(n, n)
            tangent = np.eye(3) - nn
            electric = (3 * nn - np.eye(3)) @ (p/r**3 + dp/r**2) - tangent @ ddp/r
            magnetic = -np.cross(n, dp/r**2 + ddp/r)
            energy = (electric @ electric + magnetic @ magnetic)/2
            radial_flux = n @ np.cross(electric, magnetic)
            radial_stress = energy - (n @ electric)**2 - (n @ magnetic)**2
            exact = np.linalg.norm(tangent @ p)**2/r**6
            assert np.isclose(energy + radial_stress - 2*radial_flux, exact, rtol=2e-10, atol=2e-14)
            mean = np.mean([np.linalg.norm(p - axis*(axis @ p))**2 for axis in np.eye(3)])
            assert np.isclose(mean, (2/3)*(p @ p))


def source_gain(z):
    return 1.5*(np.sin(z)/z + np.cos(z)/z**2 - np.sin(z)/z**3)


def calculate():
    spec = read("inputs.json")
    radii = read(spec["radii"])["radii"]
    a, b = radii["inner"], radii["outer"]
    payment = read(spec["payment"])["active_payment"]["annulus_mass"]
    comb = read(spec["comb"])
    period = read(spec["period"])["clock_period"]
    q, span = comb["carrier_harmonic_for_one_paid_grid"], comb["mode_half_span"]
    relative_band = span/q
    k0 = 2*np.pi*q/period
    x = k0*a
    check_real_fields()
    nodes, weights = np.polynomial.legendre.leggauss(64)
    for z in (0.3, 2.7, 9.0, 20.0):
        direct = 3/8 * np.sum(weights * (1+nodes**2)*np.cos(z*nodes))
        assert np.isclose(direct, source_gain(z), atol=2e-14)

    half = spec["finite_gate_halfwidth_inverse_carrier"]
    frequencies = np.array([1 - relative_band, 1 + relative_band])
    coeff = np.array([1.0, -(frequencies[0]/frequencies[1])**2])
    phases = np.exp(-1j * np.outer(half*nodes, frequencies))
    def quadratic(amplitudes):
        return weights @ np.abs(phases @ amplitudes)**2
    gate_factor = quadratic(coeff)/quadratic(frequencies**2 * coeff)
    whole_factor = (coeff @ coeff) / np.sum((frequencies**2 * coeff)**2)
    band_factors = frequencies[::-1]**-4
    assert band_factors[0] <= whole_factor <= band_factors[1] < gate_factor

    indices = q + np.arange(-span,span+1)
    inverse_fourth = (indices/q)**-4
    # One photon with equal populations: full-period far-energy weights proportional to omega.
    weighted = np.average(inverse_fourth, weights=indices)
    assert np.isclose(2*a/period, 5)
    assert np.isclose((2*a/period) % 2, 1)
    # Exact centre phase integer 5*q*pi. Avoid sin(large integer*pi) cancellation.
    detune = spec["shell_fractional_detuning"]
    dz = x*detune
    zd = x+dz
    gain = 1.5/x**2
    detuned_gain = 1.5*(np.sin(dz)/zd + np.cos(dz)/zd**2 - np.sin(dz)/zd**3)
    L = payment/period
    jump = L/2*((k0*a)**-4-(k0*b)**-4)
    # Independent quadrature of r Rkk (constant luminosity and G=c=1).
    radius = (b+a)/2+(b-a)*nodes/2
    area_integral = (b-a)/2*np.dot(weights, 2*L/(k0**4*radius**5))
    assert np.isclose(area_integral/jump, 1.0)
    anchor = spec["illustrative_B_anchor_absolute_error"]
    return {
        "maxwell_stress_arbitrary_direction_checks": 96,
        "rays_kr_to_Tll_over_far_u": {str(xi):sig(xi**-4.0) for xi in read(spec["flat_field"])["wave_radii_in_inverse_wavenumber"]},
        "two_line_gate": {"carrier_halfwidth":half,"full_period_bounds":list(map(sig,band_factors)),
                          "full_period_factor":sig(whole_factor),"short_gate_factor":sig(gate_factor)},
        "archive_comb": {"line_count":int(len(indices)), "carrier_ka":sig(x), "far_energy_weighted_full_period_factor":sig(weighted),
                         "required_relative_transverse_field_scale":sig(x**-2)},
        "flat_current_shell": {"signed_centre_gain":sig(gain),"fractional_radius_shift":detune,
                               "relative_gain_change":sig(detuned_gain/gain-1),
                               "relative_gain_slope_per_fractional_radius":sig(x**2-3)},
        "conditional_focusing": {"hypothetical_flat_cycle_luminosity_G_over_c5":sig(L),
                                 "single_line_inverse_B_squared_drop":sig(jump),
                                 "comb_mean_inverse_B_squared_drop":sig(jump*weighted),
                                 "single_line_inner_anchor_deficit_if_outer_one_first_order":sig(jump/2),
                                 "two_anchor_allowed_drop":sig(4*anchor/(1-anchor**2)**2)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    output = HERE/"results.json"
    if args.check:
        if data != output.read_bytes():
            raise SystemExit("2353 result mismatch")
    else:
        with output.open("xb") as handle:
            handle.write(data)
    print("2353", hashlib.sha256(data).hexdigest()[:12])
