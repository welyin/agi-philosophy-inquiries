"""Finite-energy envelopes, an exact integration-by-parts bound and a test pole."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
M=P["light_mass_MeV"]
S=P["outgoing_charge_momentum_MeV"]


def energy(k,b,d):
    return np.hypot(M,k*np.sinc(k/(2*np.sqrt(d)*b*np.pi)))


def deficit(k,b,d):
    """k-E(k) on a symmetric line with d equal nonzero components."""
    t=k/(2*np.sqrt(d)*b)
    v=t*t
    loss=k*v*(1/6-v*(1/120-v*(1/5040-v/362880)))
    c=k*np.sinc(t/np.pi)
    return loss-M*M/(energy(k,b,d)+c)


def deficit_prime(k,b,d):
    t=k/(2*np.sqrt(d)*b)
    c=k*np.sinc(t/np.pi)
    e=np.hypot(M,c)
    return (M*M/(e+c)+c*2*np.sin(t/2)**2)/e


def calc():
    m_cfg=json.loads((HERE/P["matter"]).read_text(encoding="utf8"))
    assert M==m_cfg["reference_electron_mass_MeV"]
    qlo,qhi=P["momentum_bracket_MeV"]
    bmin,bmax=P["bandwidth_MeV"]
    zlo=P["redshift"]
    zhi=zlo+.006
    a=1+zlo
    om,ol=P["Omega_m"],P["Omega_Lambda"]
    H0=P["H0_km_s_Mpc"]/P["Mpc_km"]
    hmax=math.sqrt(om*(1+zhi)**3+ol)
    qmax=(1+zhi)*qhi
    amin,amax=P["stability_momentum_window_MeV"]
    assert amin<=qlo<qmax<amax
    def c_lower(k,d):
        return k*(1-k*k/(24*d*bmin*bmin))
    def lower_delta(k):
        return k**3/(96*bmax**2)*(1-amax**2/(320*bmin**2))-M*M/c_lower(amin/2,1)
    def upper_delta(k):
        return (k+S)**3/(72*bmin**2)+M*M/(2*c_lower(S,3))
    assert lower_delta(amin)>0
    assert qlo-lower_delta(qlo)<P["measured_energy_subrange_MeV"][0]
    assert qhi-upper_delta(qhi)>P["measured_energy_subrange_MeV"][1]
    coefficient=(a**3/(96*hmax)*(1-qmax*qmax/(320*bmin*bmin))
                 -(1+S/qlo)**3/72)
    offset=M*M/qlo*(1/c_lower(amin/2,1)+1/(2*c_lower(S,3)))
    floor=coefficient*(qlo/bmax)**2-offset
    assert floor>0
    # The full premise also includes asymmetric particle-hole pairs at the
    # same momentum as the diagonal photon. Check this before interpreting a delay.
    angular_coefficient=((1-S/amin)**3/24*(1-amax**2/(80*bmin**2))
                         -(1+S/amin)**3/72)
    angular_floor=(angular_coefficient*amin**3/bmax**2
                   -M*M/(2*c_lower(amin-S,1))-M*M/c_lower(S,1))
    def gap(q,b):
        return deficit(q-S,b,1)+deficit(S,b,1)-deficit(q+S,b,3)+deficit(S,b,3)
    assert angular_floor>.53 and gap(amin,bmax)>=angular_floor
    # Test the integration and boundary signs on the midpoint of the two trial-state thresholds.
    z,w=np.polynomial.legendre.leggauss(80)
    z=(z+1)*zlo/2
    w=w*zlo/2
    g=(om*(1+z)**3+ol)**(-.5)
    minus_gprime=1.5*om*(1+z)**2*g**3
    trials=[]
    for b,q in [(bmin,qlo),(bmax,qhi)]:
        k=q*(1+z)
        def dmid(p):
            return (2*deficit(p/2,b,1)+deficit(p+S,b,3)-deficit(S,b,3))/2
        derivative=(deficit_prime(k/2,b,1)+deficit_prime(k+S,b,3))/2
        direct=w@(g*derivative)
        primitive=((dmid(q*a)/math.sqrt(om*a**3+ol)-dmid(q))
                   +w@(minus_gprime*dmid(k)))/q
        assert abs(direct-primitive)<1e-12*abs(direct)
        assert direct>floor
        trials.append({"B_MeV":b,"q0_MeV":q,"test_delay_seconds":direct/H0,
                       "by_parts_delay_seconds":primitive/H0})
    return {"interval_redshift":[zlo,zhi],"max_emission_q_MeV":qmax,
            "minimum_lower_deficit_on_stability_window_MeV":lower_delta(amin),
            "uniform_coefficient":coefficient,"mass_offset_bound":offset,
            "H0_times_missing_conformal_time_lower":floor,
            "missing_conformal_time_lower_seconds":floor/H0,
            "full_stability_minimum_directional_energy_gap_MeV":angular_floor,
            "at_27GeV_and_1TeV_actual_gap_MeV":gap(amin,bmax),
            "minimum_violation_if_isotropic_MeV":angular_floor/2,
            "test_pole_for_two_trial_states_only":trials}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc()
    if args.check:
        compare(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3688 independent-of-pole stability and arrival bounds verified")
    else:
        print(json.dumps(result,indent=2))
