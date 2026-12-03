"""Cross-test clamped public records against the kinetic energy of two released rings."""
import argparse
import hashlib
import json
from math import acos, cos, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def kinetic(sites, hop):
    shift = np.roll(np.eye(sites), 1, axis=0)
    return hop * (2*np.eye(sites) - shift - shift.T)


def check_actual_material(sites, h, angles, hidden_winding):
    # First register distinguishes miss, hit-00, hit-11. Last two represent
    # the orthogonal joint pages obtained by displacement-independent copying.
    state = np.zeros((sites, sites, 3), dtype=complex)
    for a in range(sites):
        for b in range(sites):
            d = (a-b) % sites
            state[a,b,0] = sqrt(1-h)/sites
            phase = np.exp(2j*pi*hidden_winding*d/sites)
            state[a,b,1:] = sqrt(h)*phase*np.array(
                [np.cos(angles[d]), np.sin(angles[d])])/sites
    assert abs(np.linalg.norm(state)-1) < 1e-12
    # Two distinct material spectra. The same label records replace neither.
    ja, jb = 0.4, 0.6
    ha, hb = kinetic(sites, ja), kinetic(sites, jb)
    ea = np.einsum("abr,ac,cbr",state.conj(),ha,state).real
    eb = np.einsum("abr,bc,acr",state.conj(),hb,state).real
    momentum_prob = (abs(np.fft.fft2(state, axes=(0,1), norm="ortho"))**2).sum(axis=2)
    assert sum(momentum_prob[a,b] for a in range(sites) for b in range(sites)
               if (a+b) % sites) < 1e-20
    spectra = 2*(1-np.cos(2*pi*np.arange(sites)/sites))
    measured = (momentum_prob*(ja*spectra[:,None]+jb*spectra[None,:])).sum()
    assert abs(measured-ea-eb) < 1e-12
    return round(float(ea+eb),11)


def evaluate():
    contract = read("inputs.json")
    h_values = read(contract["preparation"])["read_one_source_0_or_1"]
    n = contract["ring_sites"]
    assert n == 8 and contract["relative_positions_for_test"] == [0,4]
    angles = [min(i,n-i)*pi/n for i in range(n)]
    for d, expected in zip(contract["relative_positions_for_test"], contract["first_page_one_if_arrival"]):
        assert abs(np.sin(angles[d])**2-expected) < 1e-12
    # Great circle between orthogonal page distributions, traversed both ways.
    per_hit_floor = 2*(1-cos(pi/n))
    rows = []
    for h in h_values:
        no_winding = check_actual_material(n, h, angles, 0)
        with_winding = check_actual_material(n, h, angles, 1)
        assert abs(no_winding-h*per_hit_floor) < 1e-10
        assert abs(with_winding - 2*h*(1-cos(pi/n)*cos(2*pi/n))) < 1e-10
        rows.append({"arrival":h, "unseen_phase_zero_energy":no_winding,
                     "unseen_phase_one_winding_energy":with_winding})
    err = contract["record_errors_on_accepted_hit"]
    min_angle = acos(2*sqrt(err*(1-err)))
    floor = contract["measured_arrival_floor_on_source_zero"]*2*(1-cos(min_angle/(n//2)))
    drift = 16*contract["pulse_duration_times_hopping_over_hbar"]
    assert floor-drift > 0.09
    return {"units":"J_A + J_B", "per_hit_sharp_floor":round(per_hit_floor,11),
            "source_rows_conditional_on_initial_headroom":rows,
            "two_bin_record_floor_with_errors":round(floor,11),
            "maximum_finite_motion_energy_error":round(drift,11),
            "conservative_all_trials_floor_with_declared_read_and_timing_errors":0.09,
            "diagonal_preparation_mean_energy_before_after":[2.0,2.0],
            "equal_precise_records_fix_signed_mean_momentum":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = json.dumps(evaluate(), indent=2) + "\n"
    path = HERE/"results.json"
    if checking:
        if path.read_text(encoding="utf8") != raw:
            raise ValueError("changed joint kinetic spectra or public-record bound")
    else:
        path.write_text(raw,encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
