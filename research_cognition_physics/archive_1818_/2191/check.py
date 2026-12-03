"""Two loaded endpoints and a shared soft link-number penalty; all rates per prepared trial."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
BASIS = list(combinations(range(6), 3))
COUNT = np.array([sum(m >= 3 for m in state) for state in BASIS])
IDENTITY = np.eye(20)
K = np.kron


def same(a, b):
    np.testing.assert_allclose(a, b, atol=3e-12, rtol=0.)


def bilinear(new, old):
    matrix = np.zeros((20, 20))
    for col, state in enumerate(BASIS):
        if old not in state:
            continue
        removed = state.index(old)
        rest = state[:removed] + state[removed+1:]
        if new in rest:
            continue
        inserted = sum(m < new for m in rest)
        row = BASIS.index(tuple(sorted(rest + (new,))))
        matrix[row, col] = (-1)**(removed + inserted)
    return matrix


def color_generators():
    basis = np.eye(3)
    gens = []
    for i, j in combinations(range(3), 2):
        p = np.outer(basis[i], basis[j])
        gens.extend([(p+p.T)/2, (p-p.T)/(2j)])
    gens.extend([np.diag([1,-1,0])/2, np.diag([1,1,-2])/(2*np.sqrt(3))])
    same([[np.trace(a@b) for b in gens] for a in gens], np.eye(8)/2)
    return gens


def representation(gen, offset):
    return sum(gen[i,j]*bilinear(offset+i, offset+j)
               for i in range(3) for j in range(3))


def evolution(ham, t):
    e, v = np.linalg.eigh(ham)
    return (v*np.exp(-1j*t*e))@v.conj().T


def check():
    hop = sum(bilinear(i+3, i) for i in range(3))
    kinetic = hop + hop.T
    columns = [IDENTITY[:,0]]
    amplitudes = np.sqrt([3,4,3])
    for a in amplitudes:
        columns.append(hop@columns[-1]/a)
    c = np.column_stack(columns)
    ladder = np.diag(amplitudes,-1)
    same(c.T@c, np.eye(4))
    same(hop@c, c@ladder)
    same(kinetic@c, c@(ladder+ladder.T))
    # Left label 1: source orbital has two particles, destination one.
    indices = np.flatnonzero(COUNT == 1)
    single = c[indices,1]
    singlet = np.outer(single,single)
    matter_casimir = np.zeros((20,20),complex)
    total_casimir = matter_casimir.copy()
    for gen in color_generators():
        source, dest = representation(gen,0), representation(gen,3)
        total = source+dest
        same(total@hop, hop@total)
        same(total@c, np.zeros_like(c))
        matter_casimir += source@source
        total_casimir += total@total
    cas = total_casimir[np.ix_(indices,indices)]
    same(matter_casimir[np.ix_(indices,indices)], 4*np.eye(9)/3)
    same(cas, 3*(np.eye(9)-singlet))
    dephased = np.diag(np.diag(singlet))
    invariant_competitor = singlet/4+3*np.eye(9)/36
    for competitor in (dephased,invariant_competitor):
        same(np.trace(singlet@competitor), 1/3)
        same(np.trace(cas@competitor), 2)

    delta = CFG["delta_over_hop"]
    time = CFG["time_in_hbar_over_hop"]
    q = (COUNT[:,None]-COUNT[None,:]).ravel()
    full_penalty = delta*q*q
    full_contact = K(kinetic,IDENTITY) + K(IDENTITY,kinetic)
    embedding = K(c,c)
    action = full_penalty[:,None]*embedding + full_contact@embedding
    reduced = embedding.T@action
    same(action, embedding@reduced)
    q16 = (np.arange(4)[:,None]-np.arange(4)[None,:]).ravel()
    v = K(ladder+ladder.T,np.eye(4))+K(np.eye(4),ladder+ladder.T)
    same(reduced, v+delta*np.diag(q16*q16))
    low, high = np.flatnonzero(q16==0), np.flatnonzero(q16!=0)
    couplings = v[np.ix_(low,high)]
    second = -((couplings/(delta*q16[high]**2))@couplings.T)
    analytic = -2/delta*np.array([[3,3,0,0],[3,7,4,0],[0,4,7,3],[0,0,3,3]])
    same(second, analytic)
    evolved = evolution(reduced,time)
    state = evolved[:,0]
    prob = abs(state)**2
    same(prob.sum(),1)
    energy = delta*np.dot(q16*q16,prob)
    same(np.vdot(state, v@state), -energy)
    weights = prob.reshape(4,4)
    left_one = weights[1,:].sum()
    both_one = weights[1,1]

    theta = np.arcsin(np.sqrt(CFG["read_pulse_sin_squared"]))
    local_u = evolution(kinetic, theta)
    return_row = local_u[0,indices]
    effect = np.outer(return_row.conj(),return_row)
    factor = float(np.sum(abs(local_u.conj().T[indices,0])**2))
    same(factor,4/9)
    same(effect,factor*singlet)
    read_independent = np.trace(effect@dephased).real
    same(read_independent,4/27)
    # With no intermediate selection, number bits agree for the marked and unmarked cases.
    dark = np.zeros(16)
    dark[low] = np.array([1,-1,1,-1])/2
    same(reduced@dark,np.zeros(16))
    mixture_leak = (abs(evolved[np.ix_(high,low)])**2).sum()/4
    short_coefficient = (couplings**2).sum()/4
    err = CFG["example_errors"]
    budget = (time*(6*err["coupling_per_hop"]+9*err["penalty_per_hop"])
              +3*err["read_pulse_angle_rad"]+err["preparation_and_number_readout_joint_absolute"])
    gap = left_one*(factor-read_independent)
    assert gap > 2*budget
    return {
        "station_fock_times_station_fock": [20,20], "product_singlets":16,
        "local_fixed_k1_dimension":len(indices), "per_site_charge_casimir_k1":4/3,
        "initial_matched_sector_first_effective_matrix_in_hop_units":second,
        "ready_trial_time_ms":1000*time/(2*np.pi*CFG["hop_over_planck_Hz"]),
        "full_two_station_probabilities_kL_rows_kR_columns":weights,
        "finite_wrong_link_number_probability":prob[high].sum(),
        "mean_penalty_and_hopping_switch_off_work_in_hop_units":energy,
        "probability_left_one_any_right":left_one, "probability_both_one":both_one,
        "reverse_full_shell_local_read_calibration":factor,
        "left_one_then_left_empty_good_bad":[left_one*factor,left_one*read_independent],
        "both_one_then_left_empty_good_bad":[both_one*factor,both_one*read_independent],
        "conditional_total_station_Casimir_good_bad":[0,2],
        "matched_dark_mixture_final_wrong_link_number":[0,mixture_leak],
        "mixture_leak_short_time_coefficient":short_coefficient,
        "per_model_example_reading_error":budget,
        "remaining_separation_after_both_error_budgets":gap-2*budget
    }


def normalise(value):
    if isinstance(value,dict):
        return {key:normalise(item) for key,item in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [normalise(x) for x in value]
    if isinstance(value,(float,np.floating)):
        return round(float(value),10) or 0.
    return value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=json.dumps(normalise(check()),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8"))!=json.loads(payload):
            raise SystemExit("stored results differ")
    else:
        path.write_text(payload,encoding="utf8")
    print("2191 local matter-link PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
