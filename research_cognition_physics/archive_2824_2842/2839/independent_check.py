"""Independent four-component proton trace and projection over an arbitrary QQQL coefficient."""
import argparse
import json
from math import pi, sqrt
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
HBAR=6.582119569e-25
YEAR=365.25*86400
LIMIT=2.4e34


def gram_from_spins(mp,me,ee,p):
    one=np.eye(2); zero=np.zeros((2,2)); j=1j
    sigmas=[np.array([[0,1],[1,0]]),np.array([[0,-j],[j,0]]),np.diag([1.,-1.])]
    g0=np.diag([1.,1.,-1.,-1.])
    gi=[np.block([[zero,s],[-s,zero]]) for s in sigmas]
    g5=j*g0@gi[0]@gi[1]@gi[2]
    p_ch=[(np.eye(4)-g5)/2,(np.eye(4)+g5)/2]
    pin=mp*(g0+np.eye(4))
    pe=ee*g0-p*gi[2]+me*np.eye(4)
    result=np.array([[np.trace(pe@a@pin@g0@b.conj().T@g0)/2 for b in p_ch] for a in p_ch])
    return result.real/(mp*ee)


def evaluate():
    old=json.loads((ROOT.parent.parent/"archive_1798_1815"/"1804"/"results.json").read_text(encoding="utf-8"))
    row=old["marked_single_X_electron"]["delta_minus70"]
    wl,wr=row["electron_duql_and_qque_modulus"]
    # Original axial matching factors and alpha_5 are fixed by the 1804 low-end point.
    lower=old["split"]["ALPHA"]["at_lower_end"]
    u=lower["poles_GeV"]["U"]
    g5,a1,a2=(lower["r1"][name] for name in ("gX","duql_A","qque_A"))
    cl,cr=(g5/u)**2*a1*wl,(g5/u)**2*a2*wr
    mp,me,mpi=.93827208816,.00051099895,.1349768
    ee=(mp*mp+me*me-mpi*mpi)/(2*mp); p=sqrt(ee**2-me**2)
    rho=me/ee; eps=me/mp
    gram=gram_from_spins(mp,me,ee,p)
    assert np.linalg.norm(gram-np.array([[1.,rho],[rho,1.]]))<1e-14
    k=ee*p/(16*pi*mp)
    limit=HBAR/(YEAR*LIMIT)
    reports={}
    for label,w,upper,v,w_s,v_s in (("central",.159,.159,.169,.151,.134),
                                     ("quoted_box",.099,.219,.230,.103,.156)):
        tiny=eps*v_s/w_s
        floor=(cr*w-eps*cl*v)-tiny*(cl*upper+eps*cr*v)
        assert floor>0
        residual=k*(1-rho**2)*floor**2/(1+2*rho*tiny+tiny**2)
        reports[label]={"irreducible_rate_in_SK_limits":residual/limit,
                        "largest_partial_lifetime_years":HBAR/(YEAR*residual)}
    assert reports["central"]["irreducible_rate_in_SK_limits"]>373
    assert reports["quoted_box"]["irreducible_rate_in_SK_limits"]>144

    # Direct complex optimization with an arbitrary complex scalar and fully retained W1 terms.
    for phase in np.linspace(0,2*pi,13):
        gauge=np.array([cr*.159+eps*cl*.169*np.exp(1j*phase),
                        cl*.159*np.exp(1j*phase)+eps*cr*.169])
        for sign in (-1,1):
            ss=np.array([sign*eps*.134,.151])
            coeff=-np.vdot(ss,gram@gauge)/np.vdot(ss,gram@ss)
            joint=gauge+coeff*ss
            exact=(1-rho**2)*abs(gauge[0]*ss[1]-gauge[1]*ss[0])**2/np.vdot(ss,gram@ss)
            assert abs(np.vdot(joint,gram@joint)/exact-1)<1e-12
            assert k*np.vdot(joint,gram@joint).real/limit+1e-9>=reports["central"]["irreducible_rate_in_SK_limits"]

    moved=row["cases"]["split_at_1e13"]["comparison_rate_sandwich"][1]
    t=np.array([eps*.134,.151])
    unit=sqrt(k*np.vdot(t,gram@t).real/limit)
    safe=.5*(1-sqrt(moved))/unit
    joined=(sqrt(moved)+safe*unit)**2
    assert moved<joined<1
    # Moved S kinetic benchmark at the X mass: optically lost jumps are recorded irreversibly.
    ms=6.5*u; y=1e-22; h=y*1.0
    time=pi*sqrt(99)/(sqrt(2)*h)
    leak_upper=12*y*y*ms/(16*pi)
    assert 4*leak_upper*time<3e-5
    # With the registered matching gain, a half-radius contact can instead
    # correspond to a very short-lived *real* mediator; detuning cannot relax this
    # upper bound. One mandatory unlike-Weyl channel is enough to enforce it.
    registered=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    y_large=ms*sqrt(safe/registered["illustrative_scalar_matching_gain_at_2GeV"])
    h_large=y_large*1.0
    gamma_lower=y_large**2*ms/(16*pi)
    t_large=pi*sqrt(99)/(sqrt(2)*h_large)
    c_probability_upper=(2*sqrt(2)*h_large**2*t_large/gamma_lower)**2
    assert c_probability_upper<1e-20
    return {"spin_gram":gram.tolist(),"true_X_Wilson_coefficients_GeV_minus2":[cl,cr],
            "r1":reports,"old_r6p5_noS_rate_ceiling":moved,"central_half_safe_SC_GeV_minus2":safe,
            "r6p5_central_all_phases_rate_upper":joined,
            "if_new_mS_equals_moved_X_GeV":ms,"small_y_gate_seconds":HBAR*time,
            "four_slot_recorded_leakage_bound":4*leak_upper*time,
            "registered_contact_matching_large_y":y_large,
            "large_y_fixed_time_delivery_probability_bound":c_probability_upper}


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--write",action="store_true")
    txt=json.dumps(evaluate(),indent=2,allow_nan=False)+"\n"
    if p.parse_args().write:
        (ROOT/"independent_results.json").write_text(txt,encoding="utf-8")
    print(txt,end="")
