"""Test the tagged eight-spin birth material and the two real emission loops."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = spec_from_file_location(name, HERE / path)
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def require(left, right):
    np.testing.assert_allclose(left, right, atol=3e-13, rtol=0)


def swap(n, a, b):
    return np.eye(2**n).reshape((2,)*n+(-1,)).swapaxes(a,b).reshape((2**n,)*2)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    spins = module("spin2283", cfg["spin_basis"])
    optics = module("optics2314", cfg["old_inventory_optics"])
    old = json.loads((HERE/cfg["old_inventory_results"]).read_bytes())
    seed = json.loads((HERE/cfg["old_seed"]).read_bytes())
    small = spins.physical_basis()
    pair = np.array([0, 1, -1, 0])/math.sqrt(2)
    low = np.kron(small[:,1:4], pair[:,None])
    singlet = (np.eye(256)-swap(8,6,7))/2
    triplet = np.eye(256)-singlet
    exchange = swap(8,*cfg["emitting_swap_zero_based"])
    require(singlet@exchange@singlet, singlet/2)
    lift = 2/math.sqrt(3)*triplet@exchange@singlet
    require(lift.conj().T@lift, singlet)
    high = lift@low
    require(high.conj().T@high, np.eye(3))
    require(singlet@high, np.zeros_like(high))
    require(lift.conj().T@high, low)
    columns = np.column_stack((low,high))
    projector = columns@columns.conj().T
    block = triplet@exchange@singlet
    require(block@projector, projector@block)
    require(block.conj().T@high, math.sqrt(3)/2*low)
    spinpairs = cfg["spin_pairs_zero_based"][:3]
    def restricted(i,j):
        return small.conj().T@swap(6,i,j)@small
    pp = [(np.eye(5)-restricted(*p))/2 for p in spinpairs]
    def mix(i,j):
        h = sum((-1)**(a+b)*restricted(u,v)/2 for a,u in enumerate(spinpairs[i])
                for b,v in enumerate(spinpairs[j]))
        theta = math.pi*cfg["pair_mix_angle_pi"][0]/cfg["pair_mix_angle_pi"][1]
        half = spins.unitary(h,theta/2)
        reversal = spins.unitary(pp[i]+pp[j],-math.pi/2)
        return reversal@half@reversal.conj().T@half
    change = mix(0,1)@mix(1,2)
    select = np.eye(5)[:,1:4]
    def physical_gate(k):
        ang = math.pi*cfg["daughter_phase_angle_pi"][0]/cfg["daughter_phase_angle_pi"][1]
        phase = spins.unitary(pp[1]-pp[2], ang*(k-cfg["emission_origin"]))
        gate = change.conj().T@phase@change@phase
        u = select.conj().T@gate@select
        require(gate@select, select@u)
        require(u.conj().T@u,np.eye(3))
        return u
    start = old["same_initial_tag_j_W_R_H"]
    assert start == [3,1,2,14,0]
    assert cfg["parent_daughter_energies"] == [15,7]
    start_r = start[3]
    center = cfg["emission_origin"]
    bare_shift = cfg["parent_daughter_energies"][0]-cfg["parent_daughter_energies"][1]
    assert start_r-center == bare_shift
    require(physical_gate(center),np.eye(3))
    forward = optics.balanced(start[2]+center)
    reverse = optics.balanced(start[2]+start_r)
    def conditioned(k):
        amp = forward[k,center]*reverse[k+bare_shift,start_r]
        return amp*(physical_gate(k)@physical_gate(center).conj().T), amp
    (a,c),(b,d) = [conditioned(k) for k in cfg["marked_lower_occupations"]]
    probs=[float(c*c),float(d*d)]
    assert [round(p,12) for p in probs] == old["isolated_loop_5_and_7_conditional_probabilities"]
    overlap = np.vdot(b@a,a@b)/(3*(c*d)**2)
    require(overlap,1j/3)
    code_return = (a/c).conj().T@(a/c)
    require(code_return,np.eye(3))
    ea = np.eye(3)[:,0]
    single = abs((a/c)@ea)**2
    coherent = sum(forward[k,center]*reverse[k+bare_shift,start_r]*
                   np.exp(1j*math.pi/2*k)*physical_gate(k) for k in range(center+start[2]+1))
    p_all = np.vdot(coherent,coherent).real/3
    def clean(x):
        return round(float(x),12)+0.
    return {
        "round": cfg["round"], "six_spin_singlet_dimension": small.shape[1],
        "required_two_tag_qutrit_dimension": columns.shape[1],
        "full_eight_spin_total_zero_dimension": math.comb(8,4)-math.comb(8,3),
        "physical_B_tag_fourth_pair_triplet_probability_D_P": [0,1],
        "bare_resonant_spin_factor": clean(math.sqrt(3)/2),
        "analytic_emission_subspace_leakage": 0,
        "conditional_loop_probabilities": list(map(clean,probs)),
        "both_loops_on_prepared_material": clean((c*d)**2),
        "order_overlap_real_imag": [clean(overlap.real),clean(overlap.imag)],
        "order_quadrature_click_given_both": clean((1+overlap.imag)/2),
        "first_loop_physical_single_pair_singlet_probs_from_EA": list(map(clean,single)),
        "all_k_unread_final_stock_return_at_quarter_wave": clean(p_all),
        "old_branch_ready_fraction": old["old_ready_fraction_before_new_controls_or_triplet"],
        "old_four_pair_and_business_opportunity_fraction": seed["one_ready_set_probability"],
        "joint_heralded_eight_spin_and_paid_ledger": None,
        "measured": False,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    output=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    dest=HERE/"results.json"
    if cli.parse_args().check:
        if dest.read_bytes()!=output:
            raise SystemExit("2315 result differs")
    else:
        with dest.open("xb") as handle:
            handle.write(output)
    print("2315",sha256(output).hexdigest()[:12])
