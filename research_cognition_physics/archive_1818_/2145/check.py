"""Endpoint spectrum and recoalescence of an actually prepared pair on a ring."""
import argparse
import hashlib
import json
from math import pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def clean(x):
    return float(f"{float(x):.9g}") if abs(x) >= 1e-13 else 0.0


def flux(x, r, m):
    return np.array([int((i - x) % m < r) for i in range(m)])


def make_model(f, remote_shift):
    m = CFG["sites"]
    w = m + 1
    dim = m*w + 2
    matrix = np.zeros((dim, dim))
    reflection = list(range(dim))
    for x in range(m):
        for r in range(w):
            a = x*w + r
            n = flux(x, r, m)
            expected = np.zeros(m)
            expected[x] -= 1
            expected[(x+r) % m] += 1
            assert np.array_equal(np.roll(n, 1)-n, expected)
            matrix[a, a] = f*(n @ n) + remote_shift*(x != 0 and r in (0, m))
            reflection[a] = ((-x-r) % m)*w + r
            if r == m:
                continue
            for y in (x, (x-1) % m):
                assert np.sum(abs(n-flux(y, r+1, m))) == 1
                b = y*w + r+1
                matrix[a, b] = matrix[b, a] = -CFG["hop_over_J0"]
    for r, parent in ((0, dim-2), (m, dim-1)):
        matrix[r, parent] = matrix[parent, r] = CFG["birth_coupling_over_J0"]
        matrix[parent, parent] = f*r + CFG["isolated_parent_pair_detuning"]
    assert np.array_equal(matrix, matrix[np.ix_(reflection, reflection)])
    return matrix, reflection


def rank_mod_prime(mat, prime):
    arr = np.rint(mat).astype(np.int64) % prime
    assert np.max(abs(np.rint(mat)-mat)) == 0
    row = 0
    for col in range(arr.shape[1]):
        pivots = np.flatnonzero(arr[row:, col])
        if len(pivots) == 0:
            continue
        pivot = row + pivots[0]
        arr[[row, pivot]] = arr[[pivot, row]]
        arr[row] = arr[row] * pow(int(arr[row, col]), -1, prime) % prime
        arr[row+1:] = (arr[row+1:] - arr[row+1:, col, None] * arr[row]) % prime
        row += 1
    return row


def run(f, remote_shift):
    matrix, refl = make_model(f, remote_shift)
    m = CFG["sites"]
    w = m+1
    size = len(matrix)
    foot, wound = size-2, size-1
    dark = np.zeros(size)
    dark[np.arange(m)*w+1] = (-1)**np.arange(m)
    assert np.allclose(matrix @ dark, f*dark) and np.array_equal(dark[refl], -dark)
    detuned = matrix-f*np.eye(size)
    rank = rank_mod_prime(4*detuned, CFG["prime_for_rank_certificate"])
    assert rank == size-1
    values, vectors = np.linalg.eigh(matrix)
    mask = abs(values-f) > 1e-9
    assert sum(~mask) == 1
    clock = json.loads((HERE/CFG["previous_clock"]).read_bytes())
    phase = (values-f)*clock["clock_tick_in_hbar_over_J0"]/2
    window = (np.sinc(clock["number_of_time_addresses"]*phase/pi)/np.sinc(phase/pi))**2
    time = CFG["simultaneous_duration_in_hbar_over_J0"]
    evolution = (vectors * np.exp(-1j*values*time)) @ vectors.T
    assert np.allclose(evolution.conj().T @ evolution, np.eye(size)) and np.allclose(evolution, evolution.T)
    rows = {}
    for name, i in (("zero_field_parent", foot), ("verified_colocated_pair_zero_field", 0),
                    ("one_named_right_adjacent_pair", 1)):
        p0, pfull = (abs(evolution[k,i])**2 for k in (foot, wound))
        assert abs(np.sum(abs(evolution[:,i])**2)-1) < 2e-13
        spectral_weight=dark[i]**2/m
        assert abs(sum(vectors[i,~mask]**2)-spectral_weight) < 1e-10
        rows[name] = {
            "center_line_weight": clean(spectral_weight),
            "finite_clock_contrast": clean((vectors[i]**2) @ window),
            "zero_field_parent_probability": clean(p0),
            # Tiny transition amplitudes lose relative digits in the eigenvector sum.
            "uniform_field_parent_probability": float(f"{pfull:.4g}" if pfull < 1e-15 else f"{pfull:.7g}"),
            "any_parent_probability": clean(p0+pfull),
            "bell_given_parent_after_field_discard": clean((p0+pfull/2)/(p0+pfull)),
            "full_input_Bell_and_return_joint_probability": clean(p0+pfull/2),
        }
    assert abs(evolution[foot,1]-evolution[foot,refl[1]]) < 2e-13
    assert sum(abs(evolution[[foot,wound],1])**2) <= .5
    return {"dimension_per_root_sign":size,"integer_rank":rank,
            "nearest_other_energy_distance_over_J0":clean(min(abs(values[mask]-f))),
            "sources": rows}


def calculate():
    f = CFG["field_energy_per_bond_over_J0"]
    return {
        "registered":run(f,0),
        "same_isolated_calibrations_remote_collision_shift":run(f,CFG["other_site_contact_shift_over_J0"]),
        "separate_registered_weaker_field":run(CFG["second_calibrated_slope_over_J0"],0),
        "single_sided_adjacent_upper_bound_for_a_parent":0.5,
        "tagged_uniform_wind_control": {"additional_field_work_over_J0": CFG["sites"]*f,
            "parent_probability":1,"bell_after_flux_discard":0.5,"bell_with_true_unwinding":1},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = (json.dumps(calculate(), indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if checking:
        if dest.read_bytes()!=raw:
            raise ValueError("Stored endpoint result differs from the ring model")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
