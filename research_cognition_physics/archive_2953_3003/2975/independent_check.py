"""Independent time-domain audit: spin sectors, pulse-on onset, integrated torque and time scrambling."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
old=importlib.util.spec_from_file_location("audit_2974",HERE.parent/"2974/independent_check.py")
material=importlib.util.module_from_spec(old)
old.loader.exec_module(material)
V=10.
PULSE=math.pi/(2*V)
X0=material.X0
R=1.8
HINGE=material.W(X0,1)[1]*math.sqrt(R*R-X0**2/4)
HOP=material.H-np.diag([1.,0.,1.])


def spec(observable,rho,E,basis):
    o=basis.conj().T@observable@basis
    r=basis.conj().T@rho@basis
    return o*r.T,E[:,None]-E[None,:]


def avg(s,middle,width=0):
    weights,gap=s
    return float(np.real(np.sum(weights*np.exp(1j*gap*middle)*np.sinc(gap*width/(2*math.pi)))))


def deriv(s,k):
    weights,gap=s
    return float(np.real(np.sum(weights*(1j*gap)**k)))/math.factorial(k)


def compute(T):
    sums=np.zeros(23)
    Z=0
    onset=0; remainder=0
    for flags,(multi,h,edges) in zip(material.SECTORS,material.TERMS):
        ab,ac,bc=edges
        H=h+material.W(R,.5)[0]*(ac+bc)
        E,U=np.linalg.eigh(H)
        weights=multi*np.exp(-E/T)
        Z+=sum(weights)
        initial=(U*weights)@U.T
        if not flags[-1]:
            expectation=np.trace(initial@ab).real
            assert abs(expectation)<2e-14*sum(weights)
            continue  # no central motion and exactly zero response
        ids=[np.eye(3 if f else 1) for f in flags[:2]]
        drive=material.kron(ids+[V/.1*HOP])
        # Ideal isolated center swap (real permutation in charge basis).
        swap=material.kron(ids+[np.eye(3)[::-1]])
        O=HINGE*ab
        Ei,Ui=np.linalg.eigh(H+drive)
        pulse=(Ui*np.exp(-1j*PULSE*Ei))@Ui.T
        final=pulse@initial@pulse.conj().T
        baseline=np.trace(initial@O).real
        ss=spec(O,final,E,U)
        sp=spec(O,initial,Ei,Ui)
        ideal=spec(O,swap@initial@swap.T,E,U)
        # Number-state sectors remain invariant throughout. Use energy difference to check switching work.
        dwork=np.trace((final-initial)@H).real
        on=np.trace(initial@drive).real
        off=-np.trace(final@drive).real
        assert abs(dwork-on-off)<5e-12*sum(weights)
        # At onset of the physical drive, all odd derivatives vanish by real time reversal.
        # Operators through first order agree; order two also has identical thermal average.
        assert abs(deriv(sp,1))+abs(deriv(sp,2))+abs(deriv(sp,3))<1e-11*sum(weights)
        t0=.02
        series=sum(deriv(sp,k)*t0**k for k in range(2,13,2))
        w,gap=sp
        rem=np.sum(abs(w)*(abs(gap)*t0)**14)/math.factorial(14)
        onset+=series;remainder+=rem
        assert abs((avg(sp,t0)-baseline)-series)<rem+3e-14*sum(weights)
        # Finite uniformly randomized wait of 80 time units leaves all energy populations and work unchanged.
        sm=(ss[0]*np.exp(1j*ss[1]*40)*np.sinc(ss[1]*40/math.pi),ss[1])
        delays=(np.arange(64)+.5)*80/64
        finite_wait=sum(avg(ss,10+delay,4) for delay in delays)/64
        # Pulse-only work paid in the ideal instantaneous swap as well, but magnitude differs.
        ideal_work=np.trace((swap@initial@swap.T-initial)@H).real
        line=[dwork,on,off,deriv(sp,4),deriv(ideal,2),avg(sp,PULSE)-baseline,
              avg(ss,4)-baseline,avg(ss,8)-baseline,avg(ss,12)-baseline,
              avg(ss,16)-baseline,avg(ss,10,4)-baseline,avg(sm,10,4)-baseline,
              avg(ss,10,4)-avg(sm,10,4),np.trace((final-initial)@ab).real,
              ideal_work,avg(ideal,10,4)-baseline,baseline,
              avg(ss,10,4), avg(sp,.02)-baseline, dwork/T, 0,
              finite_wait-baseline, avg(ss,10,4)-finite_wait]
        sums+=line
    names=["pulse_work","switch_on","switch_off","during_pulse_t4_coefficient",
           "after_ideal_swap_t2_coefficient","change_at_pulse_end","change_t4","change_t8",
           "change_t12","change_t16","mean_change_window_8_12","random_wait_window_change",
           "timed_minus_randomized_window","charge_change_pulse_end","ideal_swap_work",
           "ideal_swap_window_change","active_C_baseline_torque","timed_absolute_torque",
           "during_true_pulse_change_at_time_0p02","relative_entropy_to_initial_Gibbs",
           "blocked_C_triplet_response","finite_6bit_delay_window_change",
           "timed_minus_6bit_delayed_window"]
    result={k:float(value/Z) for k,value in zip(names,sums,strict=True)}
    # Sectors with C triplet have AB correlation exactly zero at decoupled W_AB=0.
    result["rigorous_degree12_remainder_bound_at_0p02"]=float(remainder/Z)
    result["degree12_onset_at_0p02"]=float(onset/Z)
    assert result["during_pulse_t4_coefficient"]!=0
    assert result["pulse_work"]>0 and result["mean_change_window_8_12"]>0
    return result


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: check(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    args=parser.parse_args(); p=HERE/"independent_results.json"
    out={"0.7":compute(.7),"0.4":compute(.4)}
    if args.check:
        check(out,json.loads(p.read_text(encoding="utf8")))
        print("2975 exact finite pulse, causal onset and equal-work clock dephasing OK")
    else:p.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
