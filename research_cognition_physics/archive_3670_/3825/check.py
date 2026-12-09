"""Weak forward response and old production rates on the same eight orbitals."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prior():
    path = HERE.parent / "3683" / "check.py"
    spec = importlib.util.spec_from_file_location("eight_orbitals_3683", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(state, operator):
    value = np.trace(state @ operator)
    assert abs(value.imag) < 5e-13
    return value.real.item()


def run():
    cfg = read(HERE / "inputs.json")
    band = read(HERE / cfg["band"])
    endpoint = read(HERE / cfg["previous_endpoints"])
    weak = read(HERE / cfg["weak_strength"])
    old = read(HERE / cfg["previous_vertex"])
    m = band["reference_electron_mass_MeV"]
    masses = m * np.array(band["relative_masses"])
    b = band["minimum_hopping_MeV"]
    gf = weak["contact_G_MeV_inverse_squared"]
    w = np.array(endpoint["weight_endpoints"][0])
    v = math.sqrt(2) * old["ordinary_mu_vector_per_sqrt2"]
    a = math.sqrt(2) * old["ordinary_mu_axial_per_sqrt2"]
    g = math.sqrt(w[0])
    mod = prior()
    ax, _, az, _, _, etaz, beta = mod.G
    p, q_taste = mod.P, mod.I-mod.P
    f = cfg["promoted_fraction"]
    kappa = cfg["axial_kinetic_lattice_momentum_over_mass"] * m
    angle = 2 * math.asin(kappa/(2*b))
    linear = b * math.sin(angle)
    even = kappa**2/(2*b)
    h = m*beta + linear*az + even*etaz
    e = math.hypot(m, kappa)
    plus, minus = (mod.I+h/e)/2, (mod.I-h/e)/2
    number_op = math.cos(angle)*az + math.sin(angle)*etaz
    rest_holes = (mod.I-beta)/2
    np.testing.assert_allclose(ax @ rest_holes @ ax, (mod.I+beta)/2)
    assert np.linalg.norm(p@h-h@p) < 1e-14
    delta_initial = f*beta
    delta = plus@delta_initial@plus + minus@delta_initial@minus
    np.testing.assert_allclose(delta, f*m*h/e**2, atol=1e-14)
    empirical = np.zeros_like(h, dtype=complex)
    for j in range(32):
        t = math.pi*j/32
        u = mod.I*math.cos(t)-1j*h/e*math.sin(t)
        empirical += u@delta_initial@u.conj().T / 32
    np.testing.assert_allclose(empirical, delta, atol=1e-14)
    ncurrent = measure(delta, number_op)
    assert abs(ncurrent-8*f*m*linear/e**2) < 1e-14
    np.testing.assert_allclose(measure(delta, mod.I), 0, atol=1e-14)
    assert np.allclose(measure(delta, h),8*f*m)
    n = cfg["sites_per_axis"]
    length = n / b
    volume = length**3
    propagation = cfg["propagation_length_in_box_sides"] * length
    candidates = {}
    rates = {}
    for key, sign in (("positive",1), ("negative",-1)):
        d = p @ (v*mod.I-a*mod.G5) + sign*g*q_taste
        jw = np.array([measure(delta, op @ d) for op in (mod.I,*mod.G[:3])])
        np.testing.assert_allclose(jw, [0,0,0,ncurrent*(v+sign*g)/2], atol=1e-13)
        eplus = gf * (jw[0]-jw[3])/volume
        eminus = gf * (jw[0]+jw[3])/volume
        operators = mod.operators(w,v,a)
        operators[0] = mod.TRANSVERSE @ d
        rates[key] = [mod.cross(en, masses, b, operators, w, v, a)["lattice_total"]
                      for en in cfg["old_energy_replays_MeV"]]
        candidates[key] = {
            "material_weak_number_current_per_block": jw.tolist(),
            "signed_weak_to_number_current": jw[3]/ncurrent,
            "background_subtracted_E_plus_minus_MeV": [eplus, eminus],
            "half_directional_phase_rad": -(eplus-eminus)*propagation/2,
        }

    emax = max(cfg["old_energy_window_MeV"])/2
    # xi=2B sin(k/2), gives delta=||P Pi Q|| <= (E^2-m^2)/(4BE)
    block_bound = emax / (4*b)
    jac_bound = (1-(emax/(2*b))**2)**-1.5
    rate_bound = (3/8)*4*8*4*(abs(v)+abs(a))*g * block_bound**2*jac_bound
    assert np.max(np.abs(np.array(rates["positive"])-rates["negative"])) < rate_bound
    first_momentum = 2*b*math.sin(math.pi/n)
    first_nonzero = 2*math.hypot(m,first_momentum)
    next_resonance = min(2*masses[1],first_nonzero)
    amp = cfg["constructive_control_example_amplitude_MeV"]
    area = math.pi/3
    gap = min(2*m, next_resonance-2*m)
    block_error = 8*amp/gap*(1+2*area) + area*amp/(2*b)
    state_error = 24*n**3*block_error
    assert state_error < .0001
    return {
        "old_energy_grid_MeV": cfg["old_energy_replays_MeV"],
        "inclusive_Born_rates_by_sign": rates,
        "full_old_window_absolute_rate_difference_bound": rate_bound,
        "read_before_probe": {
            "per_axis_sites": n, "length_m": length*cfg["hbar_c_MeV_fm"]*1e-15,
            "twist_per_link_rad": angle, "per_particle_energy_MeV": e,
            "interband_average_period_s": math.pi/e*cfg["hbar_MeV_s"],
            "rest_pump_energy_MeV": 2*m,
            "next_rest_resonance_lower_MeV": next_resonance,
            "mean_pairs_in_light_block": 4*f,
            "mean_charge_number_increment": measure(delta,mod.I),
            "mean_excitation_energy_MeV": measure(delta,h),
            "signed_number_current_per_block_c1": ncurrent,
            "switch_on_work_of_three_seas_upper_MeV": 12*n**3*even,
        },
        "forward_candidates": candidates,
        "finite_resonant_control_example": {
            "duration_s": area/amp*cfg["hbar_MeV_s"],
            "minimum_nonzero_frequency_MeV": gap,
            "each_block_unitary_error_upper": block_error,
            "whole_box_one_body_trace_norm_error_upper": state_error,
            "all_unaddressed_bands_pump_work_upper_MeV":
                24*n**3*math.hypot(max(masses),math.sqrt(12)*b)*block_error**2,
            "weak_z_current_error_upper": state_error*max(abs(v)+abs(a),g,math.sqrt(max(w[1:])/2)),
        },
        "separation_half_directional_phase_rad": candidates["positive"]["half_directional_phase_rad"] -
                                                 candidates["negative"]["half_directional_phase_rad"],
        "independent_unit_visibility_counts_order_for_unit_SNR":
            1/(candidates["positive"]["half_directional_phase_rad"]-
               candidates["negative"]["half_directional_phase_rad"])**2,
    }


def compare(a,b):
    if isinstance(b, dict):
        assert a.keys()==b.keys()
        for k in b:
            compare(a[k],b[k])
    elif isinstance(b, list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=5e-11,abs_tol=1e-27), (a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts = parser.parse_args()
    out = run()
    ref = HERE/"results.json"
    if opts.check:
        compare(out,read(ref))
        print("3825 main checks passed")
    else:
        ref.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
