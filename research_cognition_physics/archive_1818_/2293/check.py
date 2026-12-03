"""Finite exchange triangle, single-site return, energy ledger and the inherited work receiver."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def assert_close(a, b, tol=2e-12):
    np.testing.assert_allclose(a, b, atol=tol, rtol=tol)


def rounded(a):
    a = np.asarray(np.real(a)).round(9)
    return np.where(abs(a) < 5e-10, 0., a).tolist()


def exp_h(h, t):
    values, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j*values*t)) @ vectors.conj().T


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    source = json.loads((HERE / cfg["source_contract"]).read_text(encoding="utf-8"))
    previous = json.loads((HERE / cfg["receiver_contract"]).read_text(encoding="utf-8"))
    ready = Fraction(source["ordered_and_parent_ready"]) / 2
    assert str(ready) == previous["old_tree_explicit_weak_loader_and_three_pulse_binding"]
    words = list(permutations(range(3)))
    eye = np.eye(6)
    code = eye[:, [words.index(tuple(map(int, w))) for w in cfg["word_code"]]]
    local = np.diag([float(w[0] == 0) for w in words])
    assert_close(local, code @ code.T)
    sym = np.ones(6)/sqrt(6)
    eps = np.array([(-1)**sum(a>b for i,a in enumerate(w) for b in w[i+1:]) for w in words])/sqrt(6)
    p, e = np.outer(sym, sym), np.outer(eps, eps)
    mid = eye-p-e
    swaps = []
    for i, j in cfg["bonds"]:
        tab = np.array(words)
        tab[:, [i,j]] = tab[:, [j,i]]
        swaps.append(eye[:, [words.index(tuple(w)) for w in tab]])
    sa,sb,sc = swaps
    h0 = cfg["equal_J0"]*sum(swaps)
    S = cfg["total_exchange"]
    r = S*sqrt(3)/4
    T = 4*pi/S
    assert_close(h0, S*(p-e))
    Z = mid @ sa @ mid
    X = mid @ (sb-sc) @ mid/sqrt(3)
    Y = -1j*Z@X
    for pauli in (X,Y,Z):
        assert_close(pauli @ pauli, mid)
    assert_close(Z@X+X@Z, np.zeros_like(mid))

    def bonds(theta):
        return np.array([(S+2*r*cos(theta-2*pi*k/3))/3 for k in range(3)])

    def h(theta):
        return sum(a*s for a,s in zip(bonds(theta), swaps))

    assert_close(h(.37), h0+r*(cos(.37)*Z+sin(.37)*X))

    def rotating(duration, angle):
        xi, half = r*duration, angle/2
        mag = np.hypot(xi, half)
        frame = cos(half)*mid - 1j*sin(half)*Y
        rot = cos(mag)*mid - 1j*sin(mag)/mag*(xi*Z-half*Y)
        return np.exp(-1j*S*duration)*p + np.exp(1j*S*duration)*e + frame@rot

    spin = rotating(T, 2*pi)
    static = exp_h(h(pi), T/2) @ exp_h(h(0), T/2)
    basis_pi = p+e-1j*Y
    common_half = rotating(T/2,pi)
    hold = basis_pi @ rotating(T/2,-pi) @ basis_pi.conj().T @ common_half
    continuation = basis_pi @ rotating(T/2,pi) @ basis_pi.conj().T @ common_half
    assert_close(continuation,spin)
    assert_close(spin, eye-2*mid)
    assert_close(hold, eye)
    assert_close(hold,static)
    # Equal-bond to split-bond radial ramps with calibrated area, no impulsive step.
    ramp_t = 8*pi/S
    ramp = exp_h(h0+r*Z/sqrt(3),ramp_t)
    assert_close(ramp,eye)
    assert_close(exp_h(mid,pi) @ hold,spin)
    steps = cfg["midpoint_slices"]
    split = eye.astype(complex)
    for j in range(steps):
        split = exp_h(h(2*pi*(j+.5)/steps), T/steps) @ split
    discrepancy = np.linalg.norm(split-spin,2)
    assert discrepancy < 2e-5
    for u in (spin, hold):
        assert_close(u.conj().T@h0@u,h0)

    # The actual three registered contacts of the preceding four-state receiver.
    bank = np.eye(4)
    def bank_pulse(word, lo, hi):
        addr = np.diag([sum(x==y for x,y in zip(w, word))-1 for w in words])
        down = mid @ addr @ p + e @ addr @ mid
        op = np.kron(down, np.outer(bank[hi],bank[lo]))
        op = op + op.T
        return np.eye(24)-1j*op-op@op

    cash = bank_pulse(words[0],1,3) @ bank_pulse(words[1],0,2) @ bank_pulse(words[0],0,1)
    start = np.kron(code, bank[:,:1])
    withdraw = []
    for u in (hold,spin):
        transferred = cash @ np.kron(u @ code,bank[:,:1])
        amps = np.kron(eps[None,:],bank) @ transferred
        assert_close(amps.conj().T @ amps, np.eye(2))
        withdraw.append(amps)
    assert_close(withdraw[1], np.diag([1,-1,-1,1]) @ withdraw[0])
    for j in range(4):
        assert_close(np.outer(withdraw[1][j].conj(),withdraw[1][j]),
                     np.outer(withdraw[0][j].conj(),withdraw[0][j]))
    occupation = np.sum(abs(withdraw[0])**2,axis=1)/2
    assert_close(occupation, [float(Fraction(x)) for x in previous["event_bank_probabilities_for_an_untouched_Bell_reference"]])

    def return_row(u):
        comp = code.T@u@code
        gram = comp.conj().T@comp
        bank_out = cash @ np.kron(u@code, bank[:,:1])
        formed = np.kron(e,bank) @ bank_out
        restored = start.T @ cash.conj().T @ formed
        return {"word_pass_min_max":rounded(np.linalg.eigvalsh(gram)),
                "Bell_word_joint":rounded(abs(np.trace(comp)/2)**2),
                "actually_form_trimer_min_max":rounded(np.linalg.eigvalsh(formed.conj().T@formed)),
                "form_trimer_and_reversibly_recover_Bell_word":rounded(abs(np.trace(restored)/2)**2)}

    def pointer_prob(amps,gamma):
        # Two grouped pointer states, with real overlap gamma, before reversing the receiver.
        weights = (np.diag([1,0,0,1]),np.diag([0,1,1,0]))
        returns = [cash.conj().T @ np.kron(eps[:,None], w@amps) for w in weights]
        comp = [np.trace(start.T @ rr)/2 for rr in returns]
        return abs(comp[0])**2 + abs(comp[1])**2 + 2*gamma*np.real(comp[0].conj()*comp[1])

    vis = []
    for g in cfg["pointer_real_overlap"]:
        reads = [pointer_prob(a, g) for a in withdraw]
        assert_close(reads, [(5+4*g)/9,(5-4*g)/9])
        vis.append([g,*rounded(reads)])

    driven = h(0)-h0
    logical_x = np.array([[0.,1.],[1.,0.]])
    assert_close(code.T @ driven @ code, 2*r*logical_x/3)
    blind_cost = local@h0@local + (eye-local)@h0@(eye-local) - h0
    for u, factor in ((hold,0),(spin,8/9)):
        assert_close(code.T@u.conj().T@blind_cost@u@code, factor*cfg["equal_J0"]*logical_x)
    duration_sweep = {str(d):return_row(rotating(d*T,2*pi)) for d in cfg["duration_scale_challenges"]}
    angle_sweep = {str(d):return_row(rotating(T,2*pi+d)) for d in cfg["endpoint_angle_errors_rad"]}
    # An independent preparation computes the true mechanical work on closed path segments.
    plusminus = code @ np.array([[1,1],[1,-1]]) / sqrt(2)
    def mean_change(start_states,hf,u,hi):
        return rounded(np.diag(start_states.conj().T @ (u.conj().T@hf@u-hi) @ start_states))
    first_half = exp_h(h(0),T/2)
    jump_loop = [mean_change(plusminus,h(0),eye,h0),
                 mean_change(plusminus,h(0),spin,h(0)),
                 mean_change(spin@plusminus,h0,eye,h(0))]
    half_work = [mean_change(plusminus,h(pi),common_half,h(0)),
                 mean_change(common_half@plusminus,h(0),hold@common_half.conj().T,h(pi))]
    jump_echo = [mean_change(plusminus,h(0),eye,h0),
                 mean_change(first_half@plusminus,h(pi),eye,h(0)),
                 mean_change(hold@plusminus,h0,eye,h(pi))]
    err = cfg["parameter_error_action_bound"]
    # A second readout setting. Work in J0=1 units and keep each initially measured coin.
    hh = (1+1/sqrt(3))*sa + sb + (1-1/sqrt(3))*sc
    hi, lo = (mid+mid@hh@mid)/2, (mid-mid@hh@mid)/2
    down = lo@sa@hi
    assert_close(down.T@down,hi/4)
    up_coin = np.array([[0.,0.],[1.,0.]])
    exch = np.kron(down,up_coin)
    heat_rest = np.kron(hh,np.eye(2)) + np.kron(eye,np.diag([0.,2.]))
    heat_unit = exp_h(heat_rest + .5*(exch+exch.T),2*pi)
    heat_rows=[]
    measured=[]
    for circ in (hold,spin):
        amount, joint = np.zeros(3),np.zeros(3)
        states = []
        mean_after = 0.
        for pre, weight in enumerate((.75,.25)):
            for post in range(2):
                branch = heat_unit[post::2,pre::2] @ circ @ code
                weight_bell = weight*np.linalg.norm(branch)**2/2
                idx = 1-(post-pre)
                amount[idx] += weight_bell
                joint[idx] += weight*abs(np.trace(code.T@branch)/2)**2
                mean_after += weight*np.trace(branch.conj().T@hh@branch).real/2
                if pre!=post:
                    states.append(branch)
        measured.append(states)
        assert_close(amount,[1/4,2/3,1/12])
        assert_close(mean_after,-1/3)
        heat_rows.append({"coin_plus_zero_minus":rounded(amount),
                          "same_coin_outcome_and_original_Bell_word":rounded(joint),
                          "static_trimer_energy_after_in_J0":rounded(mean_after)})
    for a,b in zip(*measured):
        assert_close(a,-b)
    assert_close([r["same_coin_outcome_and_original_Bell_word"][1] for r in heat_rows],
                 [4/9,0],2e-9)
    return {"old_source_loaded":str(ready),
            "whole_source_word_and_Bell_hold_loop":[str(ready),str(ready/9)],
            "r_T_S_in_J0_units":rounded([r,T,S]),
            "min_max_individual_positive_bond":rounded([(S-2*r)/3,(S+2*r)/3]),
            "midpoint_integrator_operator_error":rounded(discrepancy),
            "each_radial_ramp_duration_and_mean_fraction":rounded([ramp_t,1/sqrt(3)]),
            "equal_clock_closed_paths_operate_with_same_half":True,
            "return_hold":return_row(hold),"return_loop":return_row(spin),
            "work_probabilities_for_Bell_on_both_paths":rounded(occupation),
            "mean_binding_work_J0":rounded(occupation @ np.array(previous["receiver_levels_J"])),
            "pointer_overlap_hold_loop":vis,
            "independently_initialized_terminal_heat_coin_for_hold_loop":heat_rows,
            "whole_source_zero_heat_and_original_Bell_word_hold_loop":[str(ready*Fraction(4,9)),"0"],
            "applied_work_in_J0_rows_each_for_logical_X_plus_minus":{
                "loop_launch_sweep_retract":jump_loop,"static_calibration_launch_flip_retract":jump_echo,
                "forward_then_back_two_semicircles":half_work},
            "unread_site0_meter_work_J0_X_plus_minus_hold_loop":[[0,0],rounded([8/9,-8/9])],
            "duration_multiplier":duration_sweep,"angular_overrun_rad":angle_sweep,
            "robust_Bell_pass_lower_hold_upper_loop_when_both_action_errors_leq_0p05":
                rounded([(1-err)**2,(1/3+err)**2])}


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("Changed trimer loop or receiver audit")
    else:
        path.write_bytes(data)
    print("2293",sha256(data).hexdigest()[:12])
