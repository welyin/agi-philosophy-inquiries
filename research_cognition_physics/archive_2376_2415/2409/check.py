"""Measure finite thermal boundary responses in the physically accessible excitation shell."""
import argparse
import hashlib
import json
from collections import deque
from fractions import Fraction
from math import ceil, comb, log
from pathlib import Path

HERE = Path(__file__).resolve().parent


def shell_odds(size, load, faces):
    return Fraction(comb(size + faces, load), comb(size, load))


def thermometer(size, load):
    return 1 / log((size - load + 1) / load)


def free_readout(size, load, faces):
    return -thermometer(size, load) * log(float(shell_odds(size, load, faces)))


def entropy_secant(size, load, faces, step=1):
    endpoints = [load - step, load + step]
    temperatures = [thermometer(size, k) for k in endpoints]
    free = [free_readout(size, k, faces) for k in endpoints]
    return -(free[1] - free[0]) / (temperatures[1] - temperatures[0])


def sampling_design(size, load, step, ratios):
    endpoints = (load-step, load+step)
    cold, hot = (thermometer(size, k) for k in endpoints)
    probabilities = []
    for n in (4, 6):
        for k in endpoints:
            odds = shell_odds(size, k, n)
            probabilities.append(float(odds/(1+odds)))
    # Predesign a conservative acceptance band, then bound log-odds on it.
    guard = 0.01
    low, high = min(probabilities)-guard, max(probabilities)+guard
    if not 0 < low < high < 1:
        raise ValueError("Invalid probability guard")
    slope_bound = 1 / min(low*(1-low), high*(1-high))
    factor = (hot+cold)/(hot-cold)*slope_bound*(1+max(ratios))
    tolerance = min(guard, 0.075/factor)
    per_cell = ceil(log(2*10/0.05)/(2*tolerance**2))
    four, six = (entropy_secant(size,load,n,step) for n in (4,6))
    return {"half_width_in_quanta":step,"per_cell_trials_95pct_simultaneous":per_cell,
            "per_frequency_tolerance":round(tolerance,9),
            "smallest_absolute_finite_residual":round(min(abs(six-four*r) for r in ratios),9)}


def traverse(size, load, faces):
    # Physical binary occupation slots are ordered from bath to boundary.
    start = (False, (1 << load) - 1)
    pending = deque([start])
    seen = {start}
    edges = set()
    while pending:
        current = pending.popleft()
        active, slots = current
        moves = []
        if slots < (1 << size):
            moves.append((not active, slots))
        accessible = size + faces if active else size
        for index in range(accessible - 1):
            if ((slots >> index) ^ (slots >> (index + 1))) & 1:
                moves.append((active, slots ^ (3 << index)))
        for other in moves:
            edges.add((current, other))
            if other not in seen:
                seen.add(other)
                pending.append(other)
    if any((b,a) not in edges for a,b in edges):
        raise ValueError("Irreversible edge in the finite mechanism")
    counts = [sum(active == condition for active,_ in seen) for condition in (False, True)]
    assert counts == [comb(size,load),comb(size+faces,load)]
    return counts


def calculate():
    settings = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old = json.loads((HERE/settings["geometry"]).read_text(encoding="utf8"))
    entropy = -0.25*log(0.25) - 0.75*log(0.75)
    assert abs(entropy-old["relative_entropy_nat_per_pair"]) < 1e-10
    # Infer old independently measured area ratios from the old area calibration and residual.
    # Cross-check with the original mechanical file's areas below before using these values.
    reconstructed = [(6*entropy-r)/old["four_fitted_nat_per_area"] for r in old["six_entropy_minus_fitted_area_nats"]]
    geometry = json.loads((HERE/"../../archive_1818_1854/1828/results.json").read_text(encoding="utf8"))
    direct = geometry["per_label_measured_six_area"]
    if max(abs(v-w) for v,w in zip(reconstructed,direct,strict=True)) > 4e-8:
        raise ValueError("Independent mechanical areas disagree")
    ratios = [area / old["shape_area_four"] for area in direct]
    rows = []
    for size in settings["reservoir_sizes"]:
        load = (size + 1)//4
        temps = [thermometer(size,k) for k in (load-1,load,load+1)]
        finite = [entropy_secant(size,load,n) for n in settings["faces"]]
        residual = [finite[1] - finite[0]*x for x in ratios]
        shift = [x-y for x,y in zip(residual,old["six_entropy_minus_fitted_area_nats"],strict=True)]
        effect = []
        for n in settings["faces"]:
            odds = shell_odds(size, load, n)
            opened = odds/(1+odds)
            energy = n * Fraction(load, size+n)
            # Complete microcanonical entropy increment (same total E).
            # The driving observable is also computed solely from the indicator odds.
            effect.append({"faces":n, "open_probability":round(float(opened),10),
                           "mean_face_energy_given_open":round(float(energy),10),
                           "log_odds":round(log(float(odds)),10)})
        rows.append({"reservoir_slots":size,"physical_quanta":load,"temperatures":[round(v,10) for v in temps],
                     "four_six_entropy_secants":[round(v,10) for v in finite],
                     "finite_area_residuals":[round(v,10) for v in residual],
                     "max_shift_from_canonical_residual":round(max(map(abs,shift)),10),
                     "independent_trial_designs":[sampling_design(size,load,width,ratios)
                                                 for width in sorted({1,(size+1)//32})],
                     "open_sector_reads":effect})
    # Zero-field entropy fits from the field scans in Figs. 3 and 4 of Hartman et al.
    transitions = [0.94, -1.01, 0.98]
    gain = (transitions[0]-transitions[1])/2
    offset = (transitions[0]+transitions[1])/2
    return {"connected_counts_closed_open_at_M5_L2_n3":traverse(5,2,3),
            "Hartman_zero_field_fits_in_ln2_units":{
                "zero_to_one_one_to_two_two_to_three":transitions,
                "quoted_errors":[0.03,0.03,0.02],
                "alternative_single_trace_zero_to_one":[1.02,0.03],
                "gain_and_offset_from_first_two":[round(gain,6),round(offset,6)],
                "third_minus_prediction":round(transitions[2]-(gain+offset),6)},
            "canonical_per_face_entropy":round(entropy,10),"finite_baths":rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    verify = cli.parse_args().check
    output = (json.dumps(calculate(),ensure_ascii=False,indent=2)+"\n").encode()
    target = HERE/"results.json"
    if verify or target.exists():
        if target.read_bytes() != output:
            raise ValueError("Boundary predictions do not match saved results")
    else:
        with target.open("xb") as handle:
            handle.write(output)
    print("2409 main", hashlib.sha256(output).hexdigest()[:12])
