"""Test the NEC obstruction, an exact charged shell, and two KG material lines."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def cavity_lowest(nr, na, limits, b, mass, epsilon, parity, conformal_space=True):
    ri, ro = limits
    x, weights = np.polynomial.legendre.leggauss(32)
    r = ri + (ro - ri) * (x + 1) / 2
    rx = (r - ri) / (ro - ri)
    theta = np.arange(64) * 2 * math.pi / 64
    weights = weights * r * (ro - ri) / 2
    modes = np.arange(na) * 2 + 1
    angles = theta[:, None] * modes
    azimuth, derivative = ((np.cos(angles), -np.sin(angles)*modes) if parity == "cos"
                           else (np.sin(angles), np.cos(angles)*modes))
    radial_modes = np.arange(nr) * math.pi
    radial = np.cos(rx[:, None] * radial_modes)
    dr = -np.sin(rx[:, None]*radial_modes) * radial_modes / (ro-ri)

    def products(radial_factor, angular_factor):
        basis = np.einsum("ri,aj->raij", radial_factor, angular_factor)
        return basis.reshape(len(r) * len(theta), nr*na)

    basis = products(radial, azimuth)
    radial_grad = products(dr, azimuth)
    angular_grad = products(radial / r[:, None], derivative)
    measure = np.broadcast_to(weights[:, None]/len(theta), (len(r),len(theta))).ravel()
    u = (1-epsilon*r[:,None]**2*np.cos(2*theta)).ravel()

    def form(matrix, factor):
        return matrix.T @ ((factor*measure)[:, None] * matrix)

    if conformal_space:
        stiffness = form(radial_grad,1.) + form(angular_grad,1.) + form(basis,b*b + mass*mass*u**2)
        inner = form(basis,u**4)
    else:
        stiffness = form(radial_grad,1/u) + form(angular_grad,1/u) + form(basis,(b*b + mass*mass)/u)
        inner = form(basis,u)
    # Largest reciprocal eigenvalue avoids subtracting small optical lines from stiff radial modes.
    chol = np.linalg.cholesky(stiffness)
    left = np.linalg.solve(chol,inner)
    inverse_pencil = np.linalg.solve(chol,left.T).T
    return 1/np.linalg.eigvalsh((inverse_pencil + inverse_pencil.T)/2)[-1]


def finite_slope_error(limits, b, mass, epsilon, conformal_space=True):
    ri, ro = limits
    e = abs(epsilon) * ro**2
    weight_shift = 4*e + 6*e**2 + 4*e**3 + e**4
    weight_remainder = 6*e**2 + 4*e**3 + e**4
    potential_shift = mass**2 * (2*e + e**2)
    largest_ground = mass**2 + b*b + 1/ri**2
    linear_shift = (2*largest_ground - mass**2)*e
    rayleigh_error = ((mass*e)**2 + largest_ground*weight_remainder + linear_shift*weight_shift)/(1-weight_shift)
    max_shift = linear_shift + rayleigh_error
    residual = (potential_shift + largest_ground*weight_shift + max_shift*(1+weight_shift))/(1-weight_shift)
    second_spatial = min(9/ro**2, 1/ro**2 + ri/ro*(math.pi/(ro-ri))**2)
    second_lower = (second_spatial+b*b+mass**2-potential_shift)/(1+weight_shift)
    if not conformal_space:
        linear_shift = 2*largest_ground*e
        rayleigh_error = (largest_ground*e**2/(1-e) + linear_shift*e)/(1-e)
        max_shift = linear_shift + rayleigh_error
        gradient_term = 2*abs(epsilon)*ro*math.sqrt(largest_ground-mass**2)/(1-e)**2
        operator_shift = largest_ground*e/(1-e) + gradient_term
        residual = (operator_shift+largest_ground*e+max_shift*(1+e))/(1-e)
        second_lower = (second_spatial+b*b+mass**2)/(1+e)**2
    gap = second_lower-largest_ground-max_shift
    assert gap > 0
    return (rayleigh_error+residual**2/gap)/abs(epsilon)


def run():
    cfg = read("inputs.json")
    old = read(cfg["previous_material"])
    eps, m = old["positive_lapse_amplitude"], old["mass"]
    b0, b1 = old["transverse_momenta"]
    g = cfg["source_radius"]
    asym = cfg["asymptotic_U_in_central_clock_coordinates"]
    ri, ro = radii = cfg["annular_inner_outer_radius"]
    assert math.isclose(b1 * cfg["axial_coordinate_length_in_cavity"], math.pi)
    assert math.hypot(ro, cfg["axial_coordinate_length_in_cavity"]/2) < g
    assert (1-asym)/g > 5*abs(eps)*g and 1-abs(eps)*g*g > 0 and asym > 0
    # U continuous, independent interior and exterior derivatives give positive material.
    y2 = np.linspace(-1.,1.,101)
    inside = 1-eps*g*g*y2
    outside = asym+(1-asym)*g/g-eps*g**5/g**3*y2
    jump = (-(1-asym)/g + 3*eps*g*y2) - (-2*eps*g*y2)
    density = -jump/(4*math.pi*inside**2)
    assert np.allclose(inside,outside) and density.min()>0
    # Flat-slice NEC test: transverse null along +y at lapse peak.
    peaks = [-4*eps/(1+eps), 4*eps/(1-eps)]
    assert peaks[0] < 0 < peaks[1]
    gap_sq = b1*b1-b0*b0
    slope_interval = [2*gap_sq*ri*ri, 2*gap_sq*ro*ro]
    levels = []
    for nr,na in cfg["radial_angular_basis_orders"]:
        slopes = []
        for b in (b0,b1):
            values = [cavity_lowest(nr,na,radii,b,m,eps,p) for p in ("cos","sin")]
            slopes.append((values[0]-values[1])/(2*eps))
        levels.append(slopes)
    assert np.max(abs(np.subtract(*levels))) < 1e-5
    per_bin = [finite_slope_error(radii,b,m,eps) for b in (b0,b1)]
    bounds = [slope_interval[0]-sum(per_bin),slope_interval[1]+sum(per_bin)]
    difference = levels[-1][1]-levels[-1][0]
    assert bounds[0] < difference < bounds[1]
    flat = read("../1905/results.json")["models"][0]
    flat_upper = flat["high_minus_low_limit"] + sum(v["analytic_finite_window_abs_error_upper"] for v in flat["readings"])
    assert flat_upper < bounds[0]
    flat_slopes = []
    for b in (b0,b1):
        pair = [cavity_lowest(nr,na,radii,b,m,eps,p,False) for p in ("cos","sin")]
        flat_slopes.append((pair[0]-pair[1])/(2*eps))
    assert abs(difference-2*(flat_slopes[1]-flat_slopes[0])) < 1e-5
    flat_error = sum(finite_slope_error(radii,b,m,eps,False) for b in (b0,b1))
    flat_bounds = [slope_interval[0]/2-flat_error, slope_interval[1]/2+flat_error]
    assert flat_bounds[1] < bounds[0]
    return {
        "old_flat_slice_8piG_Tkk_at_peak_trough": [round(k,10) for k in peaks],
        "source_proper_rest_mass_G_units": round(g*(1-asym),9),
        "matter_shell_4pi_sigma_lower_bound_rounded_down": math.floor(1e10*((1-asym)/g-5*abs(eps)*g)/(1+abs(eps)*g*g)**2)/1e10,
        "maximum_linear_lapse_cosine_error_on_unit_circle": float(f"{eps**2/(1-eps):.10g}"),
        "proper_8pi_em_density_on_reference_diagonal": 4*eps**2,
        "material_cross_band_exact_tangent_enclosure": [round(x,7) for x in slope_interval],
        "finite_epsilon_error_enclosure_per_band": [math.ceil(x*1e7)/1e7 for x in per_bin],
        "finite_epsilon_cross_band_enclosure_outward": [math.floor(bounds[0]*1e6)/1e6,math.ceil(bounds[1]*1e6)/1e6],
        "rayleigh_ritz_numerical_signed_slopes": [round(x,5) for x in levels[-1]],
        "numerical_cross_band_check": round(difference,5),
        "same_clock_same_annulus_flat_spatial_simulator_tangent_enclosure": [round(x/2,7) for x in slope_interval],
        "same_annulus_flat_simulator_finite_minimal_scalar_enclosure_outward": [math.floor(flat_bounds[0]*1e6)/1e6,math.ceil(flat_bounds[1]*1e6)/1e6],
        "same_annulus_flat_simulator_finite_minimal_scalar_numerical_difference": round(flat_slopes[1]-flat_slopes[0],5),
        "previous_rectangular_finite_flat_model_upper": round(flat_upper,9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    wire = json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        assert result == read("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1906 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
