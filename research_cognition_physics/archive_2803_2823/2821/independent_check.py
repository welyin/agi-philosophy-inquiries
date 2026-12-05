"""Independent 2821 check in six ordered, distinguishable colour slots."""
import argparse
from fractions import Fraction
from itertools import product
import json
from math import comb, cos, factorial, pi, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def even_gaussian_moment(k):
    if k % 2:
        return 0
    return factorial(k) // (2 ** (k // 2) * factorial(k // 2))


def normalized_radial_tensor(degree):
    # Moments of a real isotropic normal, whose invariant degree-n polynomial is (x.x)^(n/2).
    row = []
    for indices in product(range(3), repeat=degree):
        weight = 1
        for colour in range(3):
            weight *= even_gaussian_moment(indices.count(colour))
        row.append(weight)
    x = np.array(row, dtype=float)
    return x / np.linalg.norm(x)


def balanced_heat_gate(population, success):
    # Unknown independent Bernoulli success. Full D tensor W, no infinite bath.
    # W begins at 1; the controlled permutation on the two total-energy sectors
    # swaps |0,1><->|1,0> and |1,1><->|0,2>.
    energy = np.array([i + j for i in range(2) for j in range(3)])
    occupied = np.zeros(6)
    occupied[[1, 4]] = [1 - population, population]
    permutation = np.array([0, 3, 4, 1, 2, 5])
    assert np.array_equal(energy, energy[permutation])
    output = (1 - success) * occupied + success * occupied[permutation]
    delta_d = np.sum(output[3:]) - population
    delta_w = np.dot(output, np.tile(np.arange(3), 2)) - 1
    assert abs(delta_d + delta_w) < 2e-14
    return float(output[3:].sum()), float(delta_w)


def evaluate():
    space, symdim = 3 ** 6, comb(8, 2)
    initial = Fraction(symdim, space)
    six = normalized_radial_tensor(6)
    split = np.kron(normalized_radial_tensor(2), normalized_radial_tensor(4))
    match = float(np.dot(six, split)**2)
    assert abs(match - 7/15) < 2e-15
    initial_central = Fraction(1, symdim)
    neutral_split = initial_central * Fraction(7, 15)
    assert neutral_split == Fraction(1, 60)
    degrees = np.array([2., 4., 6.])
    so = degrees * (degrees + 1) / 2
    su = 6 * (6 + 3) / 4
    frequencies = np.r_[so, su]
    def amplitude(value):
        return float(np.prod(np.cos(np.pi * value / (2 * frequencies))))
    assert abs(amplitude(0)-1) < 1e-14 and max(abs(amplitude(c)) for c in frequencies) < 1e-14
    # Sort by portal species before adding electric charges.
    phases = 2 * np.pi * np.array([2/3, 4/3])
    offsets = np.array([-np.pi/2, np.pi/2])
    q = lambda f: float(np.prod((1 - np.cos(phases + f*offsets))/2))
    high = q(1) * float(neutral_split)
    low = q(-1) * float(neutral_split)
    assert abs(high-(2+sqrt(3))**2 / (16*60)) < 2e-16
    center = np.exp(2j*np.pi/3)
    assert abs(center**6 - 1) < 1e-14 and min(abs(center**k-1) for k in (2,4)) > 1.7
    config = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    raw_ticket = config["per_thermal_probability_error"]
    min_path = (1+config["per_path_visibility_lower"]*cos(pi/6+config["per_path_total_phase_error"]))/2
    detector_errors = (config["arrival_and_clock_flag_error"]+2*config["end_delivery_instrument_error_each"]
                       +config["joint_path_record_error"])
    prefix_input_error = 6*0.001+config["prepared_symmetric_state_trace_distance"]
    bright_min = (1-0.0004)*min_path**2/60 - prefix_input_error - detector_errors
    assert bright_min > 0.00544 and abs(detector_errors-0.0013)<1e-12
    heat = {}
    for p in (0., .22197838392923494, .2480507469686566, .5, 1.):
        heat[str(p)] = {name:balanced_heat_gate(p, rate) for name,rate in
                        (("SO_full",high),("SO_half",high/64),("centre_blocked",0.))}
    residuals = [(1-2*p)*(bright_min-detector_errors)-4*raw_ticket
                 for p in (.22197838392923494, .2480507469686566)]
    assert min(residuals)>0.00088
    return {"SO3_bright_lower":bright_min,"charged_prohibited_upper":detector_errors,
            "two_old_histories_thermal_gap":residuals,
            "raw_symmetric_preparation_exact":str(initial),"central_given_preparation":str(initial_central),
            "two_and_four_given_central":match,"two_and_four_given_preparation":str(neutral_split),
            "before_any_screen_probability":float(initial*neutral_split),
            "colour_clock_casimirs":frequencies.tolist(),"positive_double_minus_per_accepted_preparation":high,
            "reversed_double_minus_per_accepted_preparation":low,"positive_per_raw_six_pair_attempt":float(initial)*high,
            "half_transfer_positive_per_accepted_preparation":high/64, "finite_gate_D_probability_W_level_change":heat}


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--write",action="store_true")
    out = json.dumps(evaluate(),ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if arg.parse_args().write:
        (ROOT/"independent_results.json").write_text(out,encoding="utf-8")
    print(out,end="")
