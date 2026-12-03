"""Flux-normalized spin exchange, static radial returns, and a finite-band holdout."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)


def read(path):
    return json.loads(path.read_bytes())


def close(a, b, tol=1e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=tol)


def material(config):
    spec = importlib.util.spec_from_file_location("contact_2210", HERE.parent / "2210/check.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_cfg = read(HERE / config["old_spin_matrix_and_thresholds"])
    constants = read(HERE / config["isotope_mass"])["constants"]
    mu = constants["mass_85Rb_u"] * constants["u_kg"] / 2
    h = constants["h_J_s"]
    lengths = old_cfg["s_wave_scattering_lengths_theory_atomic_units"]
    a = old.spin_h([lengths[k][0] for k in ("F0", "F2", "F4")]) * config["nominal_bohr_radius_m"]
    thresholds = np.array([0., *old_cfg["quadratic_pair_shift_Hz_per_G2"]]) * old_cfg["field_G"]**2
    return a, thresholds, mu, h


def radial(frequency, thresholds, length, momentum_factor):
    assert thresholds[1] < frequency < thresholds[2]
    k = momentum_factor * np.sqrt(frequency - thresholds[:2])
    kappa = momentum_factor * math.sqrt(thresholds[2] - frequency)
    ac = length[:2, 2]
    effective = length[:2, :2] + np.outer(ac, ac) * kappa / (1 - kappa * length[2, 2])
    m = np.sqrt(k)[:, None] * effective * np.sqrt(k)[None, :]
    scattering = np.linalg.solve(I2 + 1j * m, I2 - 1j * m)
    close(scattering.T, scattering)
    close(scattering.conj().T @ scattering, I2)
    # Cross-check directly against all three (including decaying) boundary waves.
    u = (I2 - scattering) / np.sqrt(k[:, None])
    du = -1j * np.sqrt(k[:, None]) * (I2 + scattering)
    closed = -(length[2, :2] @ du) / (1 - kappa * length[2, 2])
    all_values = np.vstack((u, closed))
    all_derivatives = np.vstack((du, -kappa * closed))
    close(all_values + length @ all_derivatives, 0, 1e-14)
    return scattering, k


def cavity_formula(conversion, cosine_squared, power_reflection):
    s = power_reflection
    return (1 - s*s) * conversion / ((1-s)**2 + 4*s*(1-(1-conversion)*cosine_squared))


def classical(conversion, s):
    return (1-s) * conversion / (1-s+2*s*conversion)


def check_at_radius(scattering, k, radius, r, samples):
    p = np.diag(np.exp(1j * k * radius))
    trip = p @ scattering @ p
    phase_difference = (k[0]-k[1]) * radius + np.angle(scattering[0,0]/scattering[1,1])/2
    conversion = abs(scattering[1,0])**2
    expected = cavity_formula(conversion, math.cos(phase_difference)**2, r*r)
    visit_sum = 0.
    power = np.eye(2, dtype=complex)
    for n in range(1, 180):
        power = trip @ power
        visit_sum += (1-r*r)**2 * r**(2*n-2) * abs(power[1,0])**2
    close(expected, visit_sum)
    rates = []
    for phase in np.arange(samples)*2*math.pi/samples:
        d = np.exp(1j * phase) * trip
        full = np.linalg.solve(I2+r*d, r*I2+d)
        close(full.conj().T @ full, I2)
        rates.append(abs(full[1,0])**2)
    alias_bound = 2*(1-r*r)*r**samples/(1-r**samples)
    assert abs(np.mean(rates)-expected) <= alias_bound
    return [float(expected), float(np.mean(rates))]


def result(config):
    a, eps, mu, h = material(config)
    hbar = h/(2*math.pi)
    factor = math.sqrt(2*mu*h)/hbar
    f, df = config["incident_total_energy_over_h_Hz"], config["energy_band_halfwidth_Hz"]
    r, n = config["outer_reflection_amplitude"], config["common_phase_settings"]
    dr = config["radius_halfwidth_nm"]*1e-9
    s = r*r
    S, k = radial(f, eps, a, factor)
    C = float(abs(S[1,0])**2)
    dk = k[0]-k[1]
    phase = np.angle(S[0,0]/S[1,1])/2
    radii = [(math.pi*(config["central_radius_fringe_order"]+offset)-phase)/dk for offset in (0, .5)]
    rates = [check_at_radius(S,k,R,r,n) for R in radii]
    plain = []
    interface_scale = math.sqrt((1-r)/(1+r))
    outer_reflection = (interface_scale**2-1)/(interface_scale**2+1)
    inner_reflection = -outer_reflection
    transmission = 2*interface_scale/(1+interface_scale**2)
    close(inner_reflection, r)
    for radius in radii:
        phase_matrix = np.diag(np.exp(1j*k*radius))
        trip = phase_matrix @ S @ phase_matrix
        full = np.linalg.solve(I2+r*trip, r*I2+trip)
        physical_return = -trip
        physical_outer = outer_reflection*I2 + transmission**2 * np.linalg.solve(
            I2-inner_reflection*physical_return, physical_return)
        close(physical_outer, -full)
        plain.append(abs(full[1,0])**2)
    # Uniform bounds for dS/df on the declared band, without sampling a line shape.
    km = factor * math.sqrt(f+df)
    wprime = math.sqrt(km)/(4*(f-df-eps[1]))
    kappamax = factor * math.sqrt(eps[2]-f+df)
    kappaprime = factor/(2*math.sqrt(eps[2]-f-df))
    assert a[2,2] < 0
    cross_norm2 = float(a[:2,2] @ a[:2,2])
    effective_bound = np.linalg.norm(a[:2,:2],2) + cross_norm2*kappamax
    ds = 2*df*(2*math.sqrt(km)*wprime*effective_bound + km*cross_norm2*kappaprime)
    cl, ch = max(0., math.sqrt(C)-ds)**2, min(1., math.sqrt(C)+ds)**2
    dkp = factor/2*(1/math.sqrt(f-df-eps[1])-1/math.sqrt(f+df))
    alias = 2*(1-s)*r**n/(1-r**n)
    radius_bounds = []
    for index, radius in enumerate(radii):
        angular = df*dkp*radius + (dk + df*dkp)*dr + math.asin(ds/abs(S[0,0]))
        assert angular < math.pi/2
        ul, uh = (math.cos(angular)**2, 1) if index == 0 else (0, math.sin(angular)**2)
        lo, hi = cavity_formula(cl,ul,s)-alias, cavity_formula(ch,uh,s)+alias
        radius_bounds.append([lo,hi])
        for test_f in np.linspace(f-df, f+df, 5):
            sample_s, sample_k = radial(test_f,eps,a,factor)
            for offset in (-dr,0,dr):
                pred, finite = check_at_radius(sample_s,sample_k,radius+offset,r,n)
                assert lo <= min(pred,finite) <= max(pred,finite) <= hi
    marked = [classical(cl,s), classical(ch,s)]
    assert radius_bounds[0][0] > marked[1] > marked[0] > radius_bounds[1][1]
    # Include the single real, static interface. Enclose the determinant over
    # each cell analytically so that there is no assumption on the beam spectrum.
    energy_cells, radius_cells = 64, 64
    local_ds = ds / energy_cells
    max_k_slope = factor / (2*math.sqrt(f-df-eps[1]))
    fixed_bounds = []
    denominators_at_same_energy = []
    for radius in radii:
        local_dd = local_ds + 2*((radius+dr)*max_k_slope*df/energy_cells + km*dr/radius_cells)
        det_error = 2*(r+r*r)*local_dd
        cell_extrema = []
        by_energy = []
        for fe in np.linspace(f-df+df/energy_cells, f+df-df/energy_cells, energy_cells):
            se, ke = radial(fe, eps, a, factor)
            clocal = abs(se[1,0])
            den_lo, den_hi = math.inf, 0.
            for re in np.linspace(radius-dr+dr/radius_cells, radius+dr-dr/radius_cells, radius_cells):
                p = np.diag(np.exp(1j*ke*re))
                denominator = abs(np.linalg.det(I2+r*p@se@p))
                assert denominator > det_error
                den_lo = min(den_lo, denominator-det_error)
                den_hi = max(den_hi, denominator+det_error)
                cell_extrema.append([((1-s)*max(0,clocal-local_ds)/(denominator+det_error))**2,
                                     ((1-s)*(clocal+local_ds)/(denominator-det_error))**2])
            by_energy.append((den_lo,den_hi))
        fixed_bounds.append([min(x[0] for x in cell_extrema),max(x[1] for x in cell_extrema)])
        denominators_at_same_energy.append(by_energy)
    for central, interval in zip(plain, fixed_bounds):
        assert interval[0] <= central <= interval[1]
    fixed_ratio = min((first[0]/second[1])**2 for first, second in zip(*denominators_at_same_energy))
    assert fixed_ratio > 1
    velocities = hbar*k/mu
    boltzmann = read(HERE / config["isotope_mass"])["constants"]["kB_J_K"]
    motion = config["relative_motion_temperature_uK"] * 1e-6
    spin = config["internal_spin_temperature_uK"] * 1e-6
    detailed_ratio = math.exp(-h*eps[1]/(boltzmann*motion))
    spin_odds = math.exp(-h*eps[1]/(boltzmann*spin))
    g = 1/(1+spin_odds)
    thermal_integrals = []
    # Absolute flux requires density and acceptance. These equal-weight bins check
    # the separately normalized rates in a common total-energy window.
    for radius in radii:
        up = down = 0.
        for sample_f in np.linspace(f-df, f+df, 21):
            sample_s, sample_k = radial(sample_f,eps,a,factor)
            p = np.diag(np.exp(1j*sample_k*radius))
            trip = p@sample_s@p
            for alpha in np.arange(n)*2*math.pi/n:
                z = np.exp(1j*alpha)*trip
                matrix = np.linalg.solve(I2+r*z, r*I2+z)
                up += math.exp(-h*sample_f/(boltzmann*motion))*abs(matrix[1,0])**2
                down += math.exp(-h*(sample_f-eps[1])/(boltzmann*motion))*abs(matrix[0,1])**2
        close(up/down, detailed_ratio)
        thermal_integrals.append(g*up-(1-g)*down)
    heat_ratio = thermal_integrals[0]/thermal_integrals[1]
    min_ratio = radius_bounds[0][0]/radius_bounds[1][1]
    assert heat_ratio >= min_ratio and thermal_integrals[1] > 0
    return {
        "single_open_partial_wave_conversion": C,
        "single_pass_relative_kinetic_energies_over_h_Hz": list(f-eps[:2]),
        "relative_speeds_m_per_s": list(velocities),
        "radius_period_um": math.pi/dk*1e6,
        "roundtrip_relative_phase_time_per_period_us": 1e6/eps[1],
        "designed_radii_um": [x*1e6 for x in radii],
        "coherent_probabilities_exact_uniform_and_finite_phase_at_center": rates,
        "plain_static_real_interface_probabilities_no_phase_averaging": plain,
        "plain_static_real_interface_probability_ranges": fixed_bounds,
        "plain_static_heat_ratio_second_to_first_lower_bound_from_separate_envelopes": fixed_bounds[1][0]/fixed_bounds[0][1],
        "plain_static_heat_ratio_second_to_first_lower_bound_matching_total_energy": fixed_ratio,
        "which_channel_logged_at_every_visit_center": classical(C,s),
        "range_at_high_and_low_radius_including_finite_phase_grid": radius_bounds,
        "logged_range_on_same_band": marked,
        "maximum_common_phase_grid_alias": alias,
        "shell_matrix_norm_variation_bound": ds,
        "thermal_up_to_down_rate_same_total_energy_window": detailed_ratio,
        "internal_initial_excited_to_lower_population": spin_odds,
        "net_internal_heat_ratio_lower_bound_any_positive_common_window": min_ratio,
        "net_heat_ratio_equal_weight_frequency_grid_check": heat_ratio,
        "minimum_centered_decision_margin_between_models": min(radius_bounds[0][0]-marked[1],marked[0]-radius_bounds[1][1])/2
    }


def canonical(value):
    if isinstance(value,dict):
        return {k:canonical(v) for k,v in value.items()}
    if isinstance(value,list):
        return [canonical(v) for v in value]
    return round(float(value), 11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    output=canonical(result(read(HERE/"inputs.json")))
    path=HERE/"results.json"
    if args.check:
        assert output==read(path)
        print("2211 verified open and closed collision channels, autonomous return and finite-window joint yield")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n", encoding="utf-8")
