"""Fixed-three-particle link. All dynamics are evaluated in the full 20-state space."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
BASIS = list(itertools.combinations(range(6), 3))
LEFT = BASIS.index((0, 1, 2))
RIGHT = BASIS.index((3, 4, 5))
N = np.array([sum(i >= 3 for i in state) for state in BASIS])
SPLIT = (N == 1) | (N == 2)
ENDS = [LEFT, RIGHT]


def forward(link):
    matrix = np.zeros((len(BASIS), len(BASIS)), complex)
    for col, state in enumerate(BASIS):
        for pos, old in enumerate(state):
            if old >= 3:
                continue
            rest = state[:pos] + state[pos+1:]
            for new in range(3, 6):
                if new in rest:
                    continue
                insertion = sum(i < new for i in rest)
                row = BASIS.index(tuple(sorted(rest+(new,))))
                matrix[row, col] += (-1)**(pos+insertion)*link[new-3, old]
    return matrix


def propagator(link, gap, t):
    k = forward(link)
    values, vec = np.linalg.eigh(k + k.conj().T + np.diag(gap*SPLIT))
    return (vec*np.exp(-1j*t*values)) @ vec.conj().T


def endpoints(gap, t):
    detunings = np.array([gap+2, gap-2])
    omega = np.sqrt(detunings**2 + 12)
    a = np.exp(-0.5j*detunings*t)*(np.cos(omega*t/2)
            + 1j*detunings/omega*np.sin(omega*t/2))
    return (a[0]+a[1])/2, (a[0]-a[1])/2


def read_rates(first, second, groups):
    rows, quad = [], []
    incoming = first[:, LEFT]
    for offset in CFG["receipt_phase_origins_in_pi"]:
        values = []
        for step in range(6):
            phases = np.exp(1j*N*np.pi*(offset+step/3))
            weight = second[LEFT, :]*phases*incoming
            values.append(sum(abs(np.sum(weight[np.isin(N, group)]))**2 for group in groups))
        rows.append(values)
        quad.append(sum((-1)**i*v for i, v in enumerate(values))/6)
    return {"twelve_full_input_rates":rows, "signed_quadratures":quad,
            "third_harmonic":np.linalg.norm(quad)}


def check():
    gap = CFG["split_cost_in_J"]
    identity = np.eye(3)
    test_link = np.array([[1, 0.2j, 0.1], [0.1, 0.7, 0.2j], [0.3j, 0.2, 1.1j]])
    for link in [identity, test_link, np.diag([1., 0.5, -0.3j])]:
        k = forward(link)
        v = k+k.conj().T
        assert np.allclose(np.linalg.matrix_power(k,3)[RIGHT,LEFT], 6*np.linalg.det(link))
        part = v[np.ix_(ENDS,np.where(SPLIT)[0])]
        assert np.allclose(part@part.conj().T, np.eye(2)*np.linalg.norm(link)**2)
    rank_two = np.array([[1,1,0],[1,1,0],[0,0,1]])
    assert np.linalg.matrix_rank(rank_two) == 2
    for t in [0.1, 1, 45, 100]:
        assert abs(propagator(rank_two,gap,t)[RIGHT,LEFT]) < 1e-12
    detuning = np.array([gap+2, gap-2])
    omega = np.sqrt(detuning**2+12)
    lower = (detuning-omega)/2
    full_time = np.pi/abs(lower[0]-lower[1])
    middle_time = full_time/2
    first = propagator(identity,gap,middle_time)
    last = propagator(identity,gap,full_time)
    for t, unitary in [(middle_time,first),(full_time,last)]:
        assert np.allclose(unitary[ENDS,LEFT], endpoints(gap,t))
        assert np.allclose(unitary.conj().T@unitary,np.eye(20))
    mid = np.array([sum(abs(first[N==k,LEFT])**2) for k in range(4)])
    end = np.array([sum(abs(last[N==k,LEFT])**2) for k in range(4)])
    max_transfer_short = np.linalg.matrix_power(forward(test_link),3)[RIGHT,LEFT]/6
    receipt = read_rates(first,first,[range(4)])
    coarse = read_rates(first,first,[(0,3),(1,2)])
    fine = read_rates(first,first,[(k,) for k in range(4)])
    signed = read_rates(first,propagator(np.diag([1,1,-1]),gap,middle_time),[range(4)])
    for item in [receipt,coarse,signed]:
        assert np.isclose(item["third_harmonic"],2*mid[0]*mid[3])
    assert np.allclose(receipt["signed_quadratures"],-np.array(signed["signed_quadratures"]))
    assert np.isclose(fine["third_harmonic"],0)
    x = np.array([[0,1],[1,0]])
    block = last[np.ix_(ENDS,ENDS)]
    bell_joint = abs(np.trace(x@block)/2)**2
    fine_bell = sum(abs(np.trace(x@np.diag(row)@block)/2)**2 for row in np.eye(2))
    assert np.isclose(bell_joint,end[3]) and np.isclose(fine_bell,end[3]/2)
    e = CFG["absolute_probability_error"]
    return {"experiment":"prospective finite link, energy unit J",
            "fock_states":len(BASIS), "split_states":int(sum(SPLIT)),
            "complex_link_determinant_test":[max_transfer_short.real,max_transfer_short.imag],
            "leading_endpoint_hop_in_J":6/gap**2, "exact_lower_gap_in_J":abs(lower[0]-lower[1]),
            "time_full_hbar_over_J":full_time, "time_full_ms":full_time*1000/(2*np.pi*CFG["J_over_h_Hz"]),
            "half_window_right_counts_0_to_3":mid, "full_window_right_counts_0_to_3":end,
            "all_time_split_ceiling":np.mean(12/omega**2),
            "full_window_transfer_floor":(1-np.sum((1-detuning/omega)/2))**2,
            "harmonic_from_two_midpoint_counts":2*mid[0]*mid[3],
            "unwritten":receipt,"public_coarse":coarse,"public_which_number":fine,
            "inverted_one_physical_rail_in_second_pulse":signed,
            "bell_joint_full":bell_joint,"bell_given_endpoint":bell_joint/(end[0]+end[3]),
            "bell_after_endpoint_identity_record_joint":fine_bell,
            "unmarked_mean_switch_off_work_in_J":gap*(end[1]+end[2]),
            "absolute_harmonic_consistency_tolerance":(np.sqrt(2)+2)*e+2*e**2,
            "full_time_unitary_error_bound":4*full_time*CFG["one_particle_hopping_and_split_error_in_J"]}


def canonical(x):
    if isinstance(x,dict):
        return {k:canonical(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [canonical(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),10) or 0.0
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = json.dumps(canonical(check()),ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    out = HERE/"results.json"
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == json.loads(payload)
    else:
        out.write_text(payload,encoding="utf-8")
    print("2190 finite fermion link PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
