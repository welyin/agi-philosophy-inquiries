"""Compare exact force response, a two-detent pointer and eight local phase settings."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BITS = np.array(list(itertools.product((0, 1), repeat=3)))
COUNT = BITS.sum(axis=1)
WALL = np.diag(COUNT*(3-COUNT))
HOP = -np.equal(np.sum(BITS[:, None] != BITS[None, :], axis=2), 1).astype(float)
COL = np.array(list(itertools.permutations(range(3))))
OLD = json.loads((HERE.parent/"2992"/"inputs.json").read_text(encoding="utf-8"))
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
T0 = OLD["hopping"]
U0 = OLD["pair_separation_costs"][0]
TP = CFG["hopping_slope"]
UP = U0*CFG["pair_cost_relative_slope"]
HSLOPE = TP*HOP+UP*WALL
GEN = np.array(CFG["G"])
COLOR_SUM = np.array(GEN[COL] @ BITS.T, float)
PHASE_BASE = np.pi*np.array(OLD["common_transport_phases_in_pi"])[COL] @ BITS.T


def phase(e):
    return CFG["f_linear"]*e+CFG["f_quadratic"]*e*e


def slope(e):
    return CFG["f_linear"]+2*CFG["f_quadratic"]*e


def xy(z):
    return [float(z.real), float(z.imag)]


def position_h(e):
    return (T0+TP*e)*HOP+(U0+UP*e)*WALL


def position_vector(e, time):
    en, v = np.linalg.eigh(position_h(e))
    return v @ (np.exp(-1j*en*time)*v[0])


def frame(e, sign, eta):
    return np.exp(1j*(PHASE_BASE + sign*(phase(e)*COLOR_SUM+eta*e*(COUNT == 3))))


def state(e, sign, time, eta):
    # The six permutations have conserved color labels. Their relative signs
    # cancel from the three observables, which act within each such component.
    return frame(e, sign, eta)*position_vector(e, time)/np.sqrt(6)


def integrated_force(e, sign, time, eta):
    # Physical -dH/de in each color component, exactly averaged in time.
    energies, v = np.linalg.eigh(position_h(e))
    diff = energies[:, None]-energies[None, :]
    integrals = time*np.exp(.5j*time*diff)*np.sinc(.5*time*diff/np.pi)
    value = 0j
    h0 = position_h(e)
    for phases, charge in zip(frame(e, sign, eta), COLOR_SUM):
        rotor = sign*(slope(e)*charge + eta*(COUNT == 3))
        deriv = HSLOPE + 1j*(rotor[:, None]-rotor[None, :])*h0
        physical = -phases[:, None]*deriv*phases[None, :].conj()
        eigenvecs = phases[:, None] * v
        op = eigenvecs.conj().T @ physical @ eigenvecs
        initial = eigenvecs[0].conj()
        value += np.sum(initial.conj()[:, None]*initial[None, :]*op*integrals)/6
    assert abs(value.imag) < 1e-10
    return float(value.real)


def third_harmonic(e, sign, time, eta):
    wave = state(e, sign, time, eta)
    angles = 2*np.pi*np.arange(8)/8
    means = [np.sum(wave[:, ::-1].conj()*wave*np.exp(1j*phi*(3-2*COUNT))).real
             for phi in angles]
    coef = np.mean(np.array(means)*np.exp(-3j*angles))
    return coef


def readouts(e, time, eta):
    h = CFG["pointer_half_separation"]
    d = CFG["volume_scan_half_separation"]
    obs = {}
    for sign in (1, -1):
        pointer = np.vdot(state(e-h, sign, time, eta), state(e+h, sign, time, eta))
        coeffs = [third_harmonic(site, sign, time, eta) for site in (e-d, e+d)]
        obs[sign] = (pointer, coeffs, integrated_force(e, sign, time, eta))
    pop = abs(position_vector(e, time))**2
    count = float(pop @ COUNT)
    plus, minus = obs[1], obs[-1]
    phase_step = (plus[1][1]/minus[1][1])/(plus[1][0]/minus[1][0])
    secant = np.angle(phase_step)/(2*d)
    force = plus[2]-minus[2]
    finite = (plus[0]-minus[0]).imag/(2*h)
    discrepancy = force+count*secant/3
    assert abs(secant+2*(sum(GEN)*slope(e)+eta)) < 1e-10
    assert abs(discrepancy-2*eta*(pop[-1]-count/3)) < 1e-10
    return {"phase_slope_difference": float(secant), "mean_right_count": count,
            "all_right_probability": float(pop[-1]), "force_by_route": [plus[2], minus[2]],
            "force_difference": force, "finite_pointer_difference": float(finite),
            "pointer_overlaps": [xy(plus[0]), xy(minus[0])],
            "probe_harmonics_by_sign_and_detent": [[xy(z) for z in obs[s][1]] for s in (1,-1)],
            "min_probe_harmonic": float(min(abs(c) for row in obs.values() for c in row[1])),
            "force_minus_volume_prediction": float(discrepancy)}


def bounds(e, time, obs):
    b = CFG["budget"]
    h = CFG["pointer_half_separation"]
    d = CFG["volume_scan_half_separation"]
    # The six permutations each have nonnegative charges, with sum G_tot=3.
    kmax = float(sum(GEN))
    f1 = abs(slope(e))
    velocity = time*np.linalg.norm(HSLOPE, 2)
    pointer_trunc = 4*f1*kmax*velocity**2*h*h+(2*h*f1*kmax)**3/(6*h)
    force_obs = (b["pointer_raw_systematics"]+b["pointer_raw_statistics"])/h
    eps_c = b["color_raw_systematics"]+b["color_raw_statistics"]
    phase_error = 4*math.asin(eps_c/obs["min_probe_harmonic"])/(2*d)
    n_error = b["count_mean_systematics"]+b["count_mean_statistics"]
    pred_error = (n_error*abs(obs["phase_slope_difference"])
                  +(obs["mean_right_count"]+n_error)*phase_error)/3
    assert abs(obs["finite_pointer_difference"]-obs["force_difference"]) <= pointer_trunc
    return {"pointer_bias_bound": float(pointer_trunc), "force_read_error": force_obs,
            "phase_secant_error": phase_error, "count_times_slope_error": pred_error,
            "absolute_discrepancy_limit": float(pointer_trunc+force_obs+pred_error)}


def compute():
    low = []
    for c in (2*U0-2*T0, 2*U0+2*T0):
        low.append(-6*T0*T0/(c+np.hypot(c,np.sqrt(12)*T0)))
    full = np.pi/(low[1]-low[0])
    cases = {}
    for e, fraction in CFG["windows"]:
        time = full*fraction
        obs = readouts(e, time, 0.)
        cases[str(e)] = {"time": time, "base": obs, "finite_error": bounds(e, time, obs),
                         "three_loaded_phase_rival": readouts(e, time, CFG["rival_conditional_phase_slope"])}
    b = CFG["budget"]
    factor = math.log(2*b["all_settings_count_upper_bound"]/b["all_settings_failure_probability"])
    shots = {key: math.ceil(span**2*factor/(2*b[key]**2))
             for key, span in [("pointer_raw_statistics",2),("color_raw_statistics",2),("count_mean_statistics",3)]}
    return {"windows": cases, "conditional_independent_shots_per_setting": shots}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, atol=5e-10, rtol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    result = HERE/"results.json"
    if args.write:
        with result.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
    else:
        compare(data, json.loads(result.read_text(encoding="utf-8")))
        print("2993: strain pointer, volume phase and conditional assisted hopping passed")
