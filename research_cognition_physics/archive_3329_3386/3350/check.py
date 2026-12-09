"""Infer an SU(4) character from independent rounded particle-hole lines."""

import argparse
from collections import Counter
from itertools import permutations, product
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
# Twice the fundamental weights in the trace-orthonormal Cartan frame.
FUND = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def dimension(a, b, c):
    return (a+1)*(b+1)*(c+1)*(a+b+2)*(b+c+2)*(a+b+c+3)//12


def tableaux_weights(a, b, c):
    shape = (a+b+c, b+c, c)
    cells = [(i, j) for i, length in enumerate(shape) for j in range(length)]
    table = [[0] * length for length in shape]
    weights = Counter()

    def fill(k, weight):
        if k == len(cells):
            weights[tuple(map(int, weight))] += 1
            return
        row, col = cells[k]
        lower = max(table[row-1][col]+1 if row else 0, table[row][col-1] if col else 0)
        for color in range(lower, 4):
            table[row][col] = color
            fill(k+1, weight + FUND[color])

    fill(0, np.zeros(3, dtype=int))
    assert sum(weights.values()) == dimension(a, b, c)
    return weights


def irreps(limit):
    # Monotonicity in each Dynkin index gives separate exhaustive finite bounds.
    caps = []
    for axis in range(3):
        index = [0, 0, 0]
        while dimension(*index) <= limit:
            index[axis] += 1
        caps.append(range(index[axis]))
    return {label: tableaux_weights(*label) for label in product(*caps) if dimension(*label) <= limit}


def all_mixtures(labels, particles, pos=0):
    if pos == len(labels):
        if particles == 0:
            yield ()
        return
    dim = dimension(*labels[pos])
    for amount in range(particles//dim+1):
        for rest in all_mixtures(labels, particles-amount*dim, pos+1):
            yield (amount,) + rest


def line(t, phi):
    return 2*t*(math.cos(phi/4)+math.sin(phi/4))


def microscopic_line_check(t, phi):
    shift = np.roll(np.eye(4), -1, axis=0)
    hop = -t*np.exp(1j*phi/4)*shift
    matrix = hop + hop.conj().T
    ground = np.ones(4) / 2
    excited = np.array([1, 1j, -1, -1j]) * ground
    energy = float(np.vdot(ground, matrix @ ground).real)
    assert abs(energy - np.linalg.eigvalsh(matrix)[0]) < 1e-12
    assert np.linalg.norm(matrix @ excited - (energy + line(t, phi))*excited) < 1e-12


def target_prediction(config, chosen, reps):
    t = config["zero_field_hopping_midpoint"]
    eta = config["hopping_relative_halfwidth"]
    angle = math.pi*config["target_angle_over_pi"]
    error = config["target_max_weight_twist_error"]
    probe_p, probe_q = [np.array(v)/np.linalg.norm(v) for v in config["target_probes"]]
    curvatures = np.zeros(2)
    zero_sum = abs_numerator = energy = support_force = 0.
    maximum = 0.
    for label, copies in chosen.items():
        w = np.array(list(reps[label].elements()))/2
        projection = w @ config["target_direction"]
        cosine = np.cos(angle*projection/4)
        energies = 2*t*(1-cosine)
        p2, q2 = (w @ probe_p)**2, (w @ probe_q)**2
        assert abs(sum(p2)-sum(q2)) < 1e-12
        zero_sum += copies*sum(p2)
        curvatures += copies*np.array([cosine @ p2, cosine @ q2])
        abs_numerator += copies*abs(cosine @ (p2-q2))
        energy += copies*sum(energies)
        support_force += copies*t/2*sum(projection*np.sin(angle*projection/4))
        maximum = max(maximum, np.max(np.abs(projection)))
    normalized = curvatures / zero_sum
    contrast = normalized[0] - normalized[1]
    hopping_error = eta*(abs_numerator/zero_sum + abs(contrast))/(1-eta)
    contrast_error = hopping_error + (1+eta)/(1-eta)*error/2
    gap = 2*t*(math.cos(angle*maximum/4)-math.sin(angle*maximum/4))
    assert contrast_error < abs(contrast)
    return {
        "zero_field_stiffness": zero_sum*t/8,
        "stiffness_P_Q_over_own_zero": normalized.tolist(),
        "P_minus_Q_over_own_zero": contrast,
        "contrast_error_hopping_only": hopping_error,
        "contrast_interval_with_target_alignment": [contrast-contrast_error, contrast+contrast_error],
        "energy_above_zero_field": energy,
        "energy_absolute_error": eta*energy + config["filled_orbitals"]*t*(1+eta)*error/2,
        "holding_torque_dE_dh": support_force,
        "minimum_particle_hole_gap": gap,
        "gap_absolute_error": eta*gap + t*(1+eta)*error/math.sqrt(2),
        "first_crossing_h_over_pi": 1/maximum,
    }


def run(config):
    count = config["filled_orbitals"]
    t = config["zero_field_hopping_midpoint"]
    reps = irreps(count)
    weights = sorted(set().union(*reps.values()))
    d = np.array(config["calibration_direction"])
    angle = math.pi*config["calibration_angle_over_pi"]
    codebook = []
    for w in weights:
        twice_code = int(d @ w)
        assert twice_code % 2 == 0
        code = twice_code//2
        assert abs(angle*code)+config["calibration_max_weight_twist_error"] < math.pi
        microscopic_line_check(t, angle*code)
        codebook.append((line(t, angle*code), code, w))
    codebook.sort()
    adjacent_gaps = [(q[0]-p[0], p[1], q[1]) for p, q in zip(codebook, codebook[1:])]
    smallest, lower, upper = min(adjacent_gaps)
    eta = config["hopping_relative_halfwidth"]
    frequency_error = (config["centroid_error"] + eta*codebook[-1][0]
                       + (1+eta)*t*config["calibration_max_weight_twist_error"]/math.sqrt(2))
    assert 2*frequency_error < smallest
    margin = smallest/2 - frequency_error
    gaussian_tail = math.erfc(margin*config["gaussian_pulse_sigma_time"])
    truncated_tail = math.sqrt(math.erfc(config["pulse_truncation_in_sigmas"]))

    labels = sorted(reps, key=lambda lab: (-dimension(*lab), lab))
    mixtures = list(all_mixtures(labels, count))
    fingerprints = []
    for mixture in mixtures:
        combined = Counter()
        for lab, copies in zip(labels, mixture):
            if copies:
                combined.update({w: copies*m for w, m in reps[lab].items()})
        fingerprints.append(combined)
    samples = {}
    for name, record in config["samples"].items():
        decoded = Counter()
        bins = []
        for center, area in record:
            fits = [(c, w) for f, c, w in codebook if abs(f-center) <= frequency_error]
            assert len(fits) == 1
            c, w = fits[0]
            multiplicity = round(area)
            assert multiplicity > 0 and abs(area-multiplicity) <= config["area_error"] < 0.5
            assert w not in decoded
            decoded[w] = multiplicity
            bins.append([c, list(w), multiplicity])
        assert sum(decoded.values()) == count
        fits = [m for m, f in zip(mixtures, fingerprints) if f == decoded]
        assert len(fits) == 1
        chosen = {lab: copies for lab, copies in zip(labels, fits[0]) if copies}
        samples[name] = {
            "decoded_code_doubled_weight_multiplicity": bins,
            "irrep_dynkin_labels_and_copies": [[list(k), v] for k, v in chosen.items()],
            "mixtures_compatible": len(fits),
            "target": target_prediction(config, chosen, reps),
        }
    root_orbit = {
        tuple(k*v for k, v in zip(signs, ordering))
        for ordering in permutations((3, -2, 0))
        for signs in product((-1, 1), repeat=3) if math.prod(signs) == 1
    }
    slopes = {int(d @ v) for v in root_orbit}
    holdout_slopes = sorted({abs(int(np.dot(config["target_direction"], v))) for v in root_orbit})
    assert 0 in slopes and 0 not in holdout_slopes
    return {
        "irreducibles": [[list(lab), dimension(*lab)] for lab in labels],
        "number_of_27_dimensional_mixtures": len(mixtures),
        "different_possible_weights": len(weights),
        "minimum_and_maximum_projected_codes": [codebook[0][1], codebook[-1][1]],
        "closest_calibration_codes": [lower, upper],
        "smallest_allowed_nominal_frequency_spacing": smallest,
        "calibration_frequency_error_radius": frequency_error,
        "empty_gap_after_both_error_budgets": smallest-2*frequency_error,
        "pulse_length": 2*config["gaussian_pulse_sigma_time"]*config["pulse_truncation_in_sigmas"],
        "area_leakage_all_27_with_truncated_pulse": count*(gaussian_tail + 2*truncated_tail),
        "high_dimension_counterexample_orbit_size": len(root_orbit),
        "high_dimension_counterexample_absolute_holdout_slopes": holdout_slopes,
        "samples": samples,
    }


def compare(current, saved):
    if isinstance(current, dict):
        assert current.keys() == saved.keys()
        for k in current:
            compare(current[k], saved[k])
    elif isinstance(current, list):
        assert len(current) == len(saved)
        for x, y in zip(current, saved):
            compare(x, y)
    else:
        assert math.isclose(current, saved, rel_tol=1e-10, abs_tol=1e-12), (current, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = run(json.loads((BASE/"inputs.json").read_text(encoding="utf-8")))
    path = BASE/"results.json"
    if args.check:
        compare(values, json.loads(path.read_text(encoding="utf-8")))
        print("3350 independent spectral decoding, response and alias bounds verified")
    else:
        path.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")
