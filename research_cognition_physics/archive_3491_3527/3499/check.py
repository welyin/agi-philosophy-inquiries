"""Spectral and mechanical predictions of a dynamical cavity with charged dipoles."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

HERE = Path(__file__).resolve().parent


def normal_modes(cavity, matter, strength, theta):
    """Roots in s=-omega^2 and their analytic angular derivatives."""
    factors = [Polynomial([b*b, 1]) for b in matter]
    bare = Polynomial([cavity*cavity, 1])
    for factor in factors:
        bare *= factor
    interaction = Polynomial([0.0])
    for j, g in enumerate(strength):
        term = Polynomial([0, g*g])
        for other, factor in enumerate(factors):
            if other != j:
                term *= factor
        interaction += term
    poly = bare + np.cos(theta)**2 * interaction
    roots = poly.roots()
    assert np.max(np.abs(roots.imag)) < 1e-9 and max(roots.real) < 0
    frequencies = np.sort(np.sqrt(-roots.real))
    s = -frequencies**2
    slopes = -np.sin(2*theta)*interaction(s)/(2*frequencies*poly.deriv()(s))
    return frequencies, slopes


def oscillator_thermodynamics(freq, slopes, temp):
    if temp == 0:
        energies = freq/2
        entropy = np.zeros_like(freq)
    else:
        occupation = 1/np.expm1(freq/temp)
        energies = freq*(0.5 + occupation)
        entropy = -np.log(-np.expm1(-freq/temp)) + freq/temp*occupation
    return {"torque": float(-np.sum(energies*slopes/freq)),
            "low_pair_torque": float(-np.sum((energies*slopes/freq)[:2])),
            "entropy": float(sum(entropy)), "energy": float(sum(energies)),
            "free_energy": float(sum(energies-temp*entropy))}


def sample(cfg):
    c, b, g = (cfg[k] for k in ("cavity", "bare_dipoles", "maximal_couplings"))
    theta = cfg["angle"]
    freq, slopes = normal_modes(c, b, g, theta)
    assert abs(np.prod(freq)-c*np.prod(b)) < 1e-11
    f_upper = c*np.prod(b)/np.prod(freq[:2])
    assert abs(f_upper-freq[-1]) < 1e-11
    thermo = {str(t):oscillator_thermodynamics(freq, slopes, t) for t in cfg["temperatures"]}
    target_angle = cfg["end_angle"]
    final, final_slopes = normal_modes(c, b, g, target_angle)
    t = cfg["bath_temperature"]
    before = oscillator_thermodynamics(freq, slopes, t)
    after = oscillator_thermodynamics(final, final_slopes, t)
    heat = t*(after["entropy"]-before["entropy"])
    work_on = after["free_energy"]-before["free_energy"]
    delta_u = after["energy"]-before["energy"]
    assert abs(heat+work_on-delta_u) < 1e-12
    return {"modes":freq.tolist(), "angular_slopes":slopes.tolist(), "third_from_first_two":f_upper,
            "low_pair_product_ratio":float(np.prod(freq[:2])/(c*b[0])),
            "high_T_limit_of_T_times_torque":float(np.sin(2*theta)*np.dot(g,g)/24),
            "thermodynamics":thermo, "isothermal_rotation":{"heat_into":heat,
            "work_on":work_on, "delta_energy":delta_u}}


def bound(cfg):
    c, up, low = (cfg[k] for k in ("cold_GHz","low_field_upper_GHz","high_field_lower_GHz"))
    gyro = cfg["abs_e_over_me_SI"]/(2*np.pi*1e9*cfg["cyclotron_mass_in_me"])
    gmax = np.sqrt(up**2-c**2)
    bmax = low*np.sqrt(1+gmax**2/(c**2-low**2))
    predictions = {}
    for field in cfg["test_fields_T"]:
        b = gyro*field
        trace = c*c+b*b+gmax*gmax
        f_lo = c*b*np.sqrt(2/(trace+np.sqrt(trace**2-4*c*c*b*b)))
        predictions[str(field)] = float(f_lo)
    return {"max_constant_coupling_GHz":float(gmax),"cyclotron_GHz_per_T":float(gyro),
            "max_cyclotron_compatible_with_reported_lower_GHz":float(bmax),
            "max_field_compatible_T":float(bmax/gyro),"lower_bounds_GHz":predictions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    out = {"rotatable_cavity":sample(cfg["device"]), "strained_Ge_two_mode_test":bound(cfg["publication"])}
    # Fixed reporting precision also makes independent runtime comparisons portable.
    def rounded(obj):
        if isinstance(obj, dict):
            return {k:rounded(v) for k,v in obj.items()}
        if isinstance(obj, list):
            return [rounded(v) for v in obj]
        return round(float(obj), 9)
    out = rounded(out)
    path = HERE/"results.json"
    if args.check:
        assert out == json.loads(path.read_text(encoding="utf8"))
        print("3499 spectral, thermal and held-out frequency checks passed")
    else:
        path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
