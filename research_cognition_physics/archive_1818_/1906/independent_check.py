"""Positive spherical sources for the axial clock profile of round 1905."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def bessel01(value):
    """I0 and I1 from their positive real Taylor series."""
    a, b = 1.0, value / 2
    sa, sb = a, b
    for j in range(1, 35):
        a *= (value / 2) ** 2 / j**2
        b *= (value / 2) ** 2 / (j * (j + 1))
        sa += a
        sb += b
    return sa, sb


def audit():
    old = read("../1905/inputs.json")
    e = old["positive_lapse_amplitude"]
    k = old["lapse_cosine_wavenumber"]
    assert (e, k, old["mass"], old["transverse_momenta"]) == (1e-5, 2, 1, [0, 4])
    assert read("../1904/inputs.json")["additional_native_excitations"] == 6
    R, C, d = 2.0, 1.01, 0.5
    z = k * R
    b_oriented = math.cosh(z) + 2 * z * math.sinh(z)
    i0, i1 = bessel01(z)
    b_axi = i0 + 2*z*i1
    assert z == 4 and 2*z*math.cosh(math.sqrt(z*z - math.pi**2)) < 57 <= b_axi

    def axial_density_weight(mu):
        t = z*mu
        s = z*math.sqrt(max(0.0, 1 - mu*mu))
        a, b = bessel01(s)
        return a*(math.cos(t) - 2*t*math.sin(t)) + 2*s*b*math.cos(t)

    assert max(axial_density_weight(j/1000) for j in range(1001)) == b_axi
    grid, weights = np.polynomial.legendre.leggauss(64)
    az = np.arange(128) * 2*math.pi/128
    nx = np.sqrt(1 - grid[:, None]**2)*np.cos(az)
    ny = np.sqrt(1 - grid[:, None]**2)*np.sin(az)
    nz = np.broadcast_to(grid[:, None], nx.shape)
    normals = np.stack((nx, ny, nz), axis=-1)
    arg = z*(nx+1j*ny)
    density = C-1-C*e*(np.cos(arg)-2*arg*np.sin(arg)).real
    aver = lambda field: float(weights @ np.mean(field, axis=1) / 2)
    assert abs(aver(density) - (C*(1-e)-1)) < 5e-15
    assert np.min(density) >= C-1-C*e*b_oriented > 0
    # Test the layer potential against its independently continued analytic field.
    sample = [(0,0,0), (0.3,-0.17,0.24), (0,0.5,0), (1.7,-0.4,0.2)]
    for point in sample:
        v = np.array(point)
        rad = np.linalg.norm(v)
        potential = 1 + aver(density/np.linalg.norm(normals-v, axis=-1))
        zz = z*complex(v[0], v[1])
        exact = (C*(1-e*cmath.cos(zz).real) if rad < 1 else
                 1 + (C-1-C*e*cmath.cos(zz/rad**2).real)/rad)
        assert abs(potential - exact) < 5e-14

    reference_s = math.pi/(2*k)
    x_anchor = reference_s
    for _ in range(12):
        x_anchor = reference_s + e*math.sin(k*x_anchor)/k
    norm = 1-e*math.cos(k*x_anchor)
    s_of = lambda x: x-e*np.sin(k*x)/k
    assert abs(s_of(x_anchor)-reference_s) < 1e-14
    xx = np.linspace(-math.pi/k, math.pi/k, 20001)
    target = 1 + e*np.cos(k*s_of(xx))
    axis_error_proved = 3*e**2/(1-e)
    assert np.max(abs(norm/(1-e*np.cos(k*xx)) - target)) < axis_error_proved

    # Equal proper displacements along the two reflection-related y paths.
    distance_y = d-e*math.sinh(k*d)/k
    clock_y = e*(math.cosh(k*d)-1)/(1-e*math.cosh(k*d))
    assert 0.49999 < distance_y < d
    mm = R*(1 - 1/C-e)
    paid = 9 * 2*math.sqrt(2)
    tidal = k*k*e/(1-e)**3
    return {
        "inputs": {"epsilon":e, "k":k, "R_in_rescaled_chart":R, "C":C, "test_d":d},
        "oriented_core": {
            "sharp_density_weight":b_oriented, "minimum_4pi_a_sigma_coordinate":C-1-C*e*b_oriented,
            "adm_mass_in_compton_units":mm, "minimum_mass_for_this_core_shape":R*e*(b_oriented-1),
            "energy_9_kappa_in_light_rest_units":paid, "alpha_g_floor_selected_shell":mm/paid,
            "alpha_g_floor_this_core_shape":R*e*(b_oriented-1)/paid},
        "all_positive_spherical_shells_with_same_axial_profile": {
            "sharp_density_weight":b_axi, "minimum_mass_in_compton_units":R*e*(b_axi-1),
            "optimal_C":1/(1-e*b_axi), "alpha_g_floor_if_spending_9_kappa":R*e*(b_axi-1)/paid},
        "axis_and_transverse_clock": {
            "marked_proper_reference":reference_s, "coordinate_of_marked_reference":x_anchor,
            "clock_period_proper_length":2*math.pi/k, "rigorous_clock_ratio_error":axis_error_proved,
            "proper_y_test_distance":distance_y, "symmetric_y_rate_change_in_xy_source":clock_y,
            "symmetric_y_rate_change_in_xz_source_or_rindler":0.0,
            "required_total_contrast_error_per_hypothesis_strictly_below":clock_y/2},
        "central_tidal_x_y_z_in_original_units":{
            "xy":[-tidal,tidal,0.], "xz":[-tidal,0.,tidal],
            "old_flat_slices":[-k*k*e/(1+e),0.,0.], "inertial_or_rindler":[0.,0.,0.]},
        "numerical_checks": {"layer_potential_points_in_shell_radius_units":sample, "layer_absolute_tolerance":5e-14,
                             "mass_quadrature_tolerance":5e-15, "analytic_density_and_clock_bounds_checked":True}}


def portable(value):
    if isinstance(value, float):
        return float(format(value, ".12g"))
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(x) for x in value]
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = portable(audit())
    wire = json.dumps(result, ensure_ascii=False, indent=2)+"\n"
    if args.check:
        assert read("independent_results.json") == result
    else:
        (HERE/"independent_results.json").write_text(wire, encoding="utf-8")
    print("1906 independent", hashlib.sha256(wire.encode()).hexdigest()[:12])
