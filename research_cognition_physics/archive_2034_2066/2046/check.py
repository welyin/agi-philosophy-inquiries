"""Finite mechanical balance on the same shell at two fixed physical lengths."""

import argparse
import hashlib
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
X = np.array([[0.,1.],[1.,0.]])
RIGHT = np.diag([0.,1.])
LEFT = np.diag([1.,0.])


def close(a,b):
    np.testing.assert_allclose(a,b,atol=3e-11,rtol=0)


def source():
    old = runpy.run_path(str(HERE/CFG["source_gate"]))
    quantum = runpy.run_path(str((HERE/CFG["source_gate"]).parent/old["INPUTS"]["previous_boundary_code"]))
    vs = old["embed_pairs"](quantum)
    us = [old["contact"](vs[j,5],math.pi/2).reshape(7,2,7,2) for j in CFG["source_routes_zero_based"]]
    ref = np.diag([.25]*2+[.1]*5)
    def term(x,y):
        r = ref.copy()
        for u,b,c in zip(us,x,y):
            r = sum(u[:,k,:,b] @ r @ u[:,k,:,c].conj().T for k in (0,1))
        return r
    w = CFG["source_block_words"]
    raw = term(w[0],w[1])-term(w[2],w[3])
    pert = 1j*float(F(CFG["source_imaginary_coefficient"]))*(raw-raw.conj().T)
    m2,_,_,_,_,dark,*_ = runpy.run_path(str(HERE/CFG["strain_and_shapes"]))["physical_basis"]()
    def swap(i,j):
        v=vs[i,j]
        return np.eye(5)-2*v@v.conj().T
    p = swap(0,2)@dark@swap(0,2)
    q = swap(1,3)@dark@swap(1,3)
    allowed = swap(1,3)@vs[1,4]
    calibrated = allowed@allowed.conj().T
    close(q@calibrated,0.)
    turn = np.eye(7,dtype=complex)
    turn[2:,2:] -= (1+1j)*p
    states = [turn@(ref+s*pert)@turn.conj().T for s in (1,-1)]
    active = np.zeros((7,7),complex)
    tested = active.copy()
    active[2:,2:],tested[2:,2:] = np.eye(5)-q, calibrated
    # Remain within the genuinely permitted old W25 bright port in the competitor.
    delta = states[0]-states[1]
    close(np.trace(delta@tested),1/28)
    exact = runpy.run_path(str(HERE/CFG["orientation_exact"]))["exact_double_alignment"]()
    assert exact == F(-3,98)
    close(np.trace(delta@active),-float(exact))
    return m2,states,active,tested


def evolution(ham,t):
    eig,u = np.linalg.eigh(ham)
    return (u*np.exp(-1j*eig*t))@u.conj().T


def solve():
    m2,states,active,tested = source()
    energy = lambda x: 2*math.sqrt(m2+1/(1+x)**2)
    x0=CFG["center_strain"]
    xl,xr=CFG["meter_strains"]
    drop=energy(xl)-energy(xr)
    omega=2*drop/math.sqrt(3)
    time=math.pi/omega
    eye=np.eye(7)
    dark_transfer=4/7*math.sin(math.pi*math.sqrt(7)/4)**2
    cell_rates={}
    barrier_work={}
    for name, mobile in (("common",eye),("only_old_bright_port_and_flat_shapes",eye-active+tested),
                         ("all_bright_blocked",eye-active)):
        rates=[]
        works=[]
        for state in states:
            row=[]
            work=[]
            weight=np.trace(state@active).real
            for sign in (1,-1):
                bias=sign*drop
                detuning=bias*eye-drop*active
                hopping=-omega/2*np.kron(mobile,X)
                # Position-L shell offsets commute with all chosen blocks, and
                # cancel from both position counts and end-point work.
                diagonal=np.kron(detuning,RIGHT)
                u=evolution(diagonal+hopping,time)
                initial=np.kron(state,LEFT)
                final=u@initial@u.conj().T
                probability=np.trace(final@np.kron(eye,RIGHT)).real
                shutdown=-np.trace(final@hopping).real
                close(shutdown, np.trace(final@diagonal).real)
                if name=="common":
                    close(probability, weight*(sign==1)+(1-weight)*dark_transfer)
                row.append(probability)
                work.append([shutdown, -bias*probability])
            rates.append(row)
            works.append(work)
        cell_rates[name]={"source_plus_then_minus_by_bias_plus_then_minus":rates,
                          "cross_contrast":rates[0][0]-rates[0][1]-rates[1][0]+rates[1][1]}
        if name=="common":
            barrier_work["barrier_off_and_remove_bias"]=works
    close(cell_rates["common"]["cross_contrast"],3/98)
    close(cell_rates["only_old_bright_port_and_flat_shapes"]["cross_contrast"],1/28)
    close(cell_rates["all_bright_blocked"]["cross_contrast"],0)
    # Pure-bright clock: the squared-frequency difference removes the tunnel gap.
    for trial_gap in (omega/2,omega,3*omega):
        plus2=trial_gap**2+(-drop+drop)**2
        minus2=trial_gap**2+(-drop-drop)**2
        close((plus2-minus2)/(4*drop), -drop)
    eta=CFG["component_relative_error"]
    evolution_error=time/2*math.hypot(eta*omega,2*eta*drop)
    evolution_error+=eta*time/2*math.hypot((1+eta)*omega,(2+2*eta)*drop)
    full_error=evolution_error+CFG["combined_extra_probability_allowance_per_setting"]
    assert full_error<3/784
    return {"two_mechanical_site_gaps":[energy(xl),energy(xr)],"positive_spectral_drop":drop,
            "secant_force_in_strain_units":drop/(xr-xl),
            "secant_force_contrast":(3/98)*drop/(xr-xl),"initial_pulse_time":math.pi/(2*(energy(0)-energy(x0))),
            "clock_omega":omega,"position_read_time":time,"flat_site_transfer":dark_transfer,
            "source_weights":[np.trace(s@active).real for s in states],"candidate_tests":cell_rates,
            "control_work":barrier_work,"alignment_clamp_source_work_contrast":-3/98*(energy(0)-energy(x0)),
            "max_corrected_balanced_partner_fidelity_if_meter_ignored":[(1+math.sqrt(p))/2 for p in (dark_transfer,1-dark_transfer)],
            "finite_motion_rate_error_bound":evolution_error,"per_cell_total_example":full_error}


def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    return round(float(x),11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(solve())
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit("Mechanical readouts differ")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
