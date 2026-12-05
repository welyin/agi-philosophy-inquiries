"""Odd-in-k neutron first moments on the two orientations of copper nitrate."""
import argparse
import json
from hashlib import sha256
from math import acos, degrees, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRANSFER_K = (0.5, 1.0, 0.75)
KB_MEV = 0.08617333262
DIMER = np.array([0.252, 0.027, 0.228])
PERIOD = np.full(3, 0.5)


def row(k):
    return [sin(2*pi*v[0])*sin(2*pi*k*v[1]) for v in (DIMER, PERIOD-DIMER)]


def bond_operator(i, j):
    # S_i.S_j = (2 Swap_ij - I)/4 on the four physical spins.
    swap = np.zeros((16, 16))
    for state in range(16):
        flipped = ((state >> i) ^ (state >> j)) & 1
        swap[state ^ (flipped << i) ^ (flipped << j), state] = 1
    return (2*swap - np.eye(16))/4


def finite_crystal(j1, j2, temperature):
    bonds = (bond_operator(0, 1) + bond_operator(2, 3), bond_operator(1, 2))
    energy, unitary = np.linalg.eigh(j1*bonds[0] + j2*bonds[1])
    weights = np.exp(-(energy-energy.min())/(temperature*KB_MEV))
    weights /= weights.sum()
    coefficients = [-2*j/3 * np.dot(weights, np.diag(unitary.T @ b @ unitary))
                    for j, b in zip((j1, j2), bonds)]
    def moment(k):
        phases = np.exp(2j*pi*np.array([0, DIMER[0]+k*DIMER[1],
                                      PERIOD[0]+k*PERIOD[1],
                                      (PERIOD+DIMER)[0]+k*(PERIOD+DIMER)[1]]))
        spin_z = np.array([[((label >> i) & 1)-0.5 for i in range(4)]
                           for label in range(16)])
        operator = unitary.T @ np.diag(spin_z @ phases) @ unitary
        gaps = energy[:, None] - energy[None, :]
        spectral_sum = np.sum(weights[None, :] * gaps * np.abs(operator)**2)
        sum_rule = sum(a*(1-np.cos(2*pi*(v[0]+k*v[1])))
                       for a,v in zip(coefficients,(DIMER,PERIOD-DIMER)))
        assert abs(spectral_sum-sum_rule) < 2e-13
        return spectral_sum
    return np.asarray(coefficients), moment


def run():
    design = np.array([row(k) for k in TRANSFER_K])
    interpolation = np.linalg.solve(design[:2].T, design[2])
    first = finite_crystal(0.448, 0.100, 0.3)
    second = finite_crystal(0.436, 0.112, 0.3)
    def moment(k, reverse=False):
        if reverse:
            return (first[1](-k) + second[1](k))/8
        return (first[1](k) + second[1](-k))/8
    difference = (first[0] - second[0])/8
    odd = np.array([(moment(k)-moment(-k))/2 for k in TRANSFER_K])
    assert np.max(abs(odd-design@difference)) < 2e-13
    assert abs(odd[:2]@interpolation-odd[2]) < 1e-13
    assert all(abs(moment(k)-moment(-k, True)) < 1e-13 for k in (*TRANSFER_K,0))
    # Kinematic accessibility of the main 0.442 meV band after remounting.
    ef = 1.847
    ki, kf = np.sqrt(np.array([ef+0.442,ef])/2.07212)
    reciprocal_a = 2*pi/(16.1*sin(radians(92.9)))
    norm_q = [sqrt(reciprocal_a**2+(2*pi*k/4.9)**2) for k in TRANSFER_K]
    angles = [degrees(acos((ki*ki+kf*kf-q*q)/(2*ki*kf))) for q in norm_q]
    assert min(angles)>20 and max(angles)<160
    def numbers(a):
        return np.asarray(a).round(10).tolist()
    return {"sample_sources":["https://arxiv.org/abs/cond-mat/9908201",
                              "https://arxiv.org/abs/cond-mat/0207678"],
            "Q_equals_1_k_0_k_order":list(TRANSFER_K), "odd_design_rows":numbers(design),
            "training_determinant":round(float(np.linalg.det(design[:2])),10),
            "holdout_coefficients":numbers(interpolation),
            "holdout_common_moment_error_multiplier":round(1+float(sum(abs(interpolation))),10),
            "Q_inverse_angstrom":numbers(norm_q), "scattering_angles_deg_at_0p442_meV":numbers(angles),
            "illustrative_two_open_four_spin_segments_per_Cu_meV":{
                "J1_J2_meV":[[0.448,0.100],[0.436,0.112]], "temperature_K":0.3,
                "odd_bond_coefficients_per_Cu":numbers(difference),
                "odd_moments_original":numbers(odd), "odd_moments_mirror":numbers(-odd),
                "h_1_k_0_l_0_same_moment":round(float(moment(0)),10)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(), ensure_ascii=False, indent=2)+"\n").encode()
    result_path = HERE/"independent_results.json"
    if args.check or result_path.exists():
        assert result_path.read_bytes() == blob
    else:
        result_path.write_bytes(blob)
    print("2432 independent",sha256(blob).hexdigest()[:12])
