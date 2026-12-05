"""A four-site RVB analyzer which rejects all j=1,2 components in the time difference."""
import argparse
import json
from hashlib import sha256
from itertools import combinations
from math import exp, pi, sin, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def swap(i, j):
    op = np.zeros((16, 16))
    for state in range(16):
        different = ((state >> i) ^ (state >> j)) & 1
        op[state ^ (different << i) ^ (different << j), state] = 1
    return op


def run():
    ident = np.eye(16)
    xx = (swap(0,1)+swap(2,3))/2
    xy = (swap(1,2)+swap(0,3))/2
    ex, ey = (ident-xx)/2, (ident-xy)/2
    mean, diff = (ex+ey)/2, ex-ey
    j2 = sum(swap(i,j) for i,j in combinations(range(4), 2))
    eig, vec = np.linalg.eigh(j2)
    blocks = [vec[:, abs(eig-j*(j+1))<1e-9] for j in (0,1,2)]
    p0 = blocks[0] @ blocks[0].T
    assert np.max(abs((ident-p0) @ (diff @ (xx+xy) - (xx+xy) @ diff)))<1e-12
    energies, modes = np.linalg.eigh(xx+xy)
    def analyzed(angle):
        evolution = (modes * np.exp(-0.5j * angle * energies)) @ modes.T
        return evolution.conj().T @ diff @ evolution
    handedness = (analyzed(pi/2)-analyzed(3*pi/2))/sqrt(3)
    assert np.max(abs(handedness-p0 @ handedness @ p0)) < 1e-12
    assert np.max(abs(handedness @ handedness-p0)) < 1e-12
    assert np.max(abs(handedness.real))<1e-12
    assert np.max(abs(p0@(mean-ident/2)@handedness + handedness@(mean-ident/2)@p0))<1e-12
    def average(psi, op):
        return float(np.vdot(psi,op@psi).real)
    singlet = np.array([0,1,-1,0])/sqrt(2)
    original = np.kron(singlet,singlet)
    records = {}
    for sign in (1,-1):
        psi = (ident-1j*sign*swap(1,2)) @ original/sqrt(2)
        values = [average(psi,op) for op in (ex,ey,handedness,analyzed(pi/2),analyzed(3*pi/2))]
        records[str(sign)] = [round(v,10) for v in values]
    assert abs(abs(records["1"][3]-records["-1"][3])-1.5)<1e-10
    def two_time_contrast(f, decay_ms):
        return 1.5*(exp(-1/decay_ms)*sin(2*pi*f*0.001)
                    - exp(-3/decay_ms)*sin(2*pi*f*0.003))
    def bounds(xs):
        # Diagonalization may assign either signed zero to an exact zero eigenvalue.
        return [round(float(min(xs)),10)+0.0,round(float(max(xs)),10)+0.0]
    return {
        "source":"https://arxiv.org/abs/1202.6361",
        "j_effect_bounds":{str(j):{"mean_pair":bounds(np.linalg.eigvalsh(v.T@mean@v)),
                                    "pair_difference":bounds(np.linalg.eigvalsh(v.T@diff@v))}
                           for j,v in enumerate(blocks)},
        "signed_convention_J_positive_primitive_exp_minus_i_sign_S23_pi_over_4":
            {"readout_order":["E_x","E_y","Y_0","D_at_T_over_4","D_at_3T_over_4"],
             "per_preparation":records},
        "real_data":{"mean_valence_projection":[0.76,0.07],"oscillation_Hz":[250,10],
                     "one_over_e_ms":[6,1],"absolute_J_over_h_Hz":[120,10]},
        "printed_width_example_mean_0p69":{"minimum_j0_if_absolute_all_bond_readout":0.76,
                                          "maximum_abs_Y0":round(sqrt(1-16*0.19**2),10)},
        "two_time_difference_of_preparation_contrasts":{
            "times_ms":[1,3],"ideal":3.0,"center_with_transferable_exponential":
                round(two_time_contrast(250,6),10),
            "rectangular_printed_ranges_with_transferable_exponential":
                bounds([two_time_contrast(240,5),two_time_contrast(250,7)])}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    result_path = HERE/"independent_results.json"
    if args.check or result_path.exists():
        assert result_path.read_bytes() == blob
    else:
        result_path.write_bytes(blob)
    print("2434 independent",sha256(blob).hexdigest()[:12])
