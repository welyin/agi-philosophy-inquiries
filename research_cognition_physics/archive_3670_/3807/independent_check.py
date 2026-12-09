"""Finite Bragg work and distinguishable endpoint density with matched thermal spectral moments."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def recoil(cfg, wave_number):
    mass = cfg["atomic_mass_87Rb_u"] * cfg["u_kg"]
    return cfg["h_Js"] * (wave_number * 1e6)**2 / (8 * math.pi**2 * mass) / 1000


def response_kernels(lines, frequency, duration):
    forward = np.sinc((lines-frequency)*duration)**2
    reverse = np.sinc((lines+frequency)*duration)**2
    return forward-reverse, lines*(forward+reverse)


def boxes(cfg, wave_number):
    rpt, test = cfg["reported"], cfg["conditional_design"]
    lines = np.array(test["positive_lines_kHz"])
    drives = test["three_frequency_anchors_kHz"]
    kt = test["common_kBT_over_h_kHz"]
    t = rpt["one_dimensional_duration_ms"]
    amp = test["proposed_weak_amplitude_kHz"]
    rs = [response_kernels(lines, f, t) for f in drives]
    matrix = np.vstack([*[p for p, _ in rs], lines, 1 / np.tanh(lines/(2*kt))])
    _, singular, right = np.linalg.svd(matrix, full_matrices=True)
    assert singular[-1] > 0.1
    v = right[-1] * np.sign(right[-1, 1])
    ans = []
    for direction in (1, -1):
        strength = np.maximum(0, direction*v)
        strength *= recoil(cfg, wave_number) / (strength @ lines)
        thermal = np.exp(-lines/kt)
        plus = strength / (1-thermal)
        minus = thermal*plus
        observations = []
        for f, (momentum, heat) in zip(drives, rs):
            phi2 = (math.pi*t*amp)**2
            p = phi2 * float(strength @ momentum)
            e = phi2 * float(strength @ heat)
            # Independent calculation of the linear cosine susceptibility at switch-off
            # using the causal integral int_0^t sin(2*pi*(s±f)*u) du.
            close = lines-f
            far = lines+f
            cosine = -amp/2 * (strength @ ((1-np.cos(2*math.pi*t*close))/close
                                           + (1-np.cos(2*math.pi*t*far))/far))
            assert abs(e - f*p + amp*cosine) < 1e-12
            observations.append({"drive_kHz": f, "impulse_per_atom_hbar_q": p,
                                 "absorbed_energy_over_h_kHz": e, "effective_kHz": e/p,
                                 "endpoint_cosine_change_per_atom": float(cosine)})
        ans.append({"positive_frequency_weights": list(plus), "negative_frequency_weights": list(minus),
                    "dissipative_weights": list(strength), "static_factor": float(sum(plus+minus)),
                    "first_moment_kHz": float(lines @ (plus-minus)), "frequencies": observations})
    assert abs(ans[0]["static_factor"] - ans[1]["static_factor"]) < 1e-12
    assert all(abs(a["impulse_per_atom_hbar_q"] - b["impulse_per_atom_hbar_q"]) < 1e-12
               for a, b in zip(ans[0]["frequencies"], ans[1]["frequencies"]))
    return ans


def free_atom(cfg, q, nmax):
    rpt = cfg["reported"]
    tau, amp = rpt["three_dimensional_duration_ms"], rpt["three_dimensional_amplitude_kHz"]
    f = recoil(cfg, q)
    n = np.arange(-nmax, nmax+1)
    coupling = np.full(2*nmax, amp/2)
    # Coefficients in the rotating plane-wave basis exp(i*n*(qx-2*pi*f*t)).
    h = np.diag(n**2*f-n*f) + np.diag(coupling, 1) + np.diag(coupling, -1)
    e, u = np.linalg.eigh(h)
    state = u @ (np.exp(-2j*math.pi*tau*e)*u[nmax, :].conj())
    probabilities = np.abs(state)**2
    p, energy = float(n @ probabilities), float(f*(n*n) @ probabilities)
    cosine = float(np.real(np.vdot(state[1:], state[:-1])))
    assert abs(energy-f*p+amp*cosine) < 1e-12
    return {"q_per_um": q, "recoil_kHz": f, "impulse_hbar_q": p, "energy_over_h_kHz": energy,
            "endpoint_cosine_change": cosine, "end_work_over_h_Hz": 1000*(energy-f*p),
            "effective_kHz": energy/p}


def calculate(cfg):
    r, d = cfg["reported"], cfg["conditional_design"]
    q, spread = r["q_per_um"], r["q_halfwidth_per_um"]
    trials = boxes(cfg, q)
    bounds = [boxes(cfg, q-spread), boxes(cfg, q+spread)]
    central_index = 1
    endpoint_ranges = []
    for i in (0, 1):
        endpoint_ranges.append(sorted(b[i]["frequencies"][central_index]["endpoint_cosine_change_per_atom"]
                                      for b in bounds))
    extra = d["max_endpoint_stat_error"] + d["max_endpoint_total_other_error"]
    assert endpoint_ranges[0][1] + extra < 0 < endpoint_ranges[1][0] - extra
    n = math.ceil(4*math.log(2/d["endpoint_tail"])/d["max_endpoint_stat_error"]**2)
    refs = [free_atom(cfg, v, max(d["reference_free_momentum_cutoffs"])) for v in (q-spread, q, q+spread)]
    coarse = free_atom(cfg, q, min(d["reference_free_momentum_cutoffs"]))
    assert abs(coarse["impulse_hbar_q"]-refs[1]["impulse_hbar_q"]) < 1e-12
    power, error = r["final_paper_energy_power_exponent_and_error"]
    v_ratio = d["new_half_amplitude_ratio"]
    return {"two_candidate_spectra": trials,
            "central_reference_temperature_kBT_over_h_kHz": recoil(cfg,r["central_density_per_um_approx"])*r["central_reduced_temperature_approx"],
            "free_atom_reference": refs,
            "free_atom_on_resonance_two_state_probability": math.sin(math.pi*r["three_dimensional_duration_ms"]*r["three_dimensional_amplitude_kHz"])**2,
            "free_atom_unbounded_quadratic_probability": (math.pi*r["three_dimensional_duration_ms"]*r["three_dimensional_amplitude_kHz"])**2,
            "endpoint_ranges_due_to_reported_q": endpoint_ranges, "endpoint_total_halfwidth": extra,
            "sufficient_independent_shots_each_endpoint": n,
            "power_half_amplitude_response_relative": {"center": v_ratio**power,
                                                       "reported_exponent_box": [v_ratio**(power+error), v_ratio**(power-error)],
                                                       "quadratic": v_ratio**2}}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 12)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate(read(HERE/"independent_inputs.json")))
    out = HERE/"independent_results.json"
    if args.check:
        if read(out) != result:
            raise SystemExit("stored result differs")
        print("3807 independent finite-pulse work and three-impulse test verified")
    else:
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
