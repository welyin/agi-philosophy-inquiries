"""Finite zero-total-momentum rotor sector, with entrywise lower mixing proof."""
import argparse
import cmath
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def round_numbers(value):
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, list):
        return [round_numbers(item) for item in value]
    if isinstance(value, dict):
        return {key: round_numbers(item) for key, item in value.items()}
    return value


def probabilities(energies, temperature):
    weights = [math.exp(-energy / temperature) for energy in energies]
    return [weight / sum(weights) for weight in weights]


def exponential_bounds(x):
    term = F(1)
    partial = term
    for n in range(1, 21):
        term *= x / n
        partial += term
    omitted = term * x / 21
    return partial, partial + omitted / (1 - x / 22)


def mixing(energies, temperature, contacts, quantum):
    levels = len(energies)
    exp_lo, exp_hi = exponential_bounds(F(str(quantum)) / temperature)
    hot_lo, hot_hi = 1 / (1 + exp_hi), 1 / (1 + exp_lo)
    lower = [[F(0) for _ in energies] for _ in energies]
    upper = [[F(0) for _ in energies] for _ in energies]
    for k in range(levels):
        other = (k + 1) % levels
        lo, hi = sorted([k, other], key=lambda i: energies[i])
        r = F(energies[hi] - energies[lo]) / F(str(quantum))
        assert r.denominator == 1
        r = int(r)
        lower[lo][hi], upper[lo][hi] = hot_lo**r / 4, hot_hi**r / 4
        lower[hi][lo], upper[hi][lo] = (1-hot_hi)**r / 4, (1-hot_lo)**r / 4
    scale = 10**22
    for i in range(levels):
        lower[i][i] = 1 - sum(upper[i])
    matrix = [[int(scale*x) for x in row] for row in lower]
    assert contacts > 0 and contacts & (contacts-1) == 0
    for _ in range(contacts.bit_length()-1):
        matrix = [[sum(matrix[i][k]*matrix[k][j] for k in range(levels)) // scale
                   for j in range(levels)] for i in range(levels)]
    residual = scale - sum(min(row[j] for row in matrix) for j in range(levels))
    return residual, scale


def kick_spectrum(size, angle, winding):
    states = []
    for d in range(size):
        step = min(d, size-d) / (size//2)
        phase = cmath.exp(2j*math.pi*winding*d/size)
        states.append((phase*math.cos(angle*step), phase*math.sin(angle*step)))
    w = []
    for q in range(size):
        modes = [sum(states[d][c]*cmath.exp(-2j*math.pi*q*d/size)
                     for d in range(size))/size for c in range(2)]
        w.append(sum(abs(mode)**2 for mode in modes))
    assert abs(sum(w)-1) < 1e-12
    return w


def gain(energies, probabilities_k, weights):
    size = len(energies)
    return sum(p*w*(energies[(k+q)%size]-energies[k]) for k,p in enumerate(probabilities_k)
               for q,w in enumerate(weights))


def calculate():
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    prev = json.loads((HERE/inp["upstream_readout"]).read_text(encoding="utf-8"))
    size, T = inp["ring_sites"], inp["temperature_over_K"]
    assert size == 6 and inp["pair_hopping_K"] == 1
    energy = [0, 1, 3, 4, 3, 1]
    angular = [2*math.pi*k/size for k in range(size)]
    assert max(abs(e - 2*(1-math.cos(a))) for e,a in zip(energy,angular)) < 1e-12
    p = probabilities(energy, T)
    mean = sum(x*y for x,y in zip(p,energy))
    gamma = sum(x*math.cos(a) for x,a in zip(p,angular))
    assert abs(gamma-(1-mean/2)) < 1e-12
    residue, scale = mixing(energy, T, inp["contacts"], inp["thermal_quantum_K"])
    error = inp["error_per_clamped_page"]
    angle = math.acos(2*math.sqrt(error*(1-error)))
    ideal = kick_spectrum(size, math.pi/2, 0)
    winding = kick_spectrum(size, math.pi/2, 1)
    sharp = 2*gamma*(1-math.cos(math.pi/size))
    def point(k):
        return [int(i==k) for i in range(size)]
    assert abs(sharp-gain(energy,p,ideal)) < 1e-12
    assert abs(gain(energy,p,winding)-gamma*gain(energy,point(0),winding)) < 1e-12
    arrivals = [row["arrival"] for row in prev["source_rows_conditional_on_initial_headroom"]]
    h = inp["arrival_floor"]
    clamped = h*2*gamma*(1-math.cos(2*angle/size))
    timing = 16*inp["new_pulse_Jtau_over_hbar"]
    archived_timing = prev["maximum_finite_motion_energy_error"]
    other = inp["other_ring_sites"]
    e8 = [2*(1-math.cos(2*math.pi*k/other)) for k in range(other)]
    missing = sum(probabilities(e8,T)[k] for k in (1,3,5,7))
    return round_numbers({
        "units": "J = J_A + J_B = K; times in hbar/J; T column means k_B T / K",
        "six_energies": energy, "six_sector_gibbs": p, "mean_energy": mean, "gamma": gamma,
        "per_hit_geodesic_ground": gain(energy,point(0),ideal), "per_hit_geodesic_thermal": sharp,
        "per_hit_winding_thermal": gain(energy,p,winding), "q_mass_geodesic": ideal,
        "q_mass_one_winding": winding,
        "conditional_upstream_all_arrival_trials_geodesic": [h0*sharp for h0 in arrivals],
        "thermal_all_trials_two_imperfect_pages": clamped,
        "old_timing_budget": archived_timing, "new_timing_budget": timing,
        "preparation_joint_trace_distance_rational": {"numerator":residue, "denominator":scale},
        "conservative_new_all_trials_floor": clamped-timing-8*residue/scale,
        "old_all_trials_lower_estimate": clamped-archived_timing-8*residue/scale,
        "initial_k_plus1_minus1_winding_energy_changes":[gain(energy,point(k),winding) for k in (1,size-1)],
        "nonresonant_eight_ring_gibbs_missing_mass": missing,
        "true_two_ring_thermal_cells_per_offer_max":4,
        "stock_thermal_cells_max":4*inp["contacts"], "class_control_fair_bits":2*inp["contacts"],
        "finite_preparation_contacts":inp["contacts"],
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    expected = calculate()
    content = json.dumps(expected,ensure_ascii=False,indent=2) + "\n"
    target = HERE/"results.json"
    if opt.check:
        if json.loads(target.read_text(encoding="utf-8")) != expected:
            raise SystemExit("results differ")
    else:
        target.write_text(content,encoding="utf-8")
    print("2132", hashlib.sha256(content.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
