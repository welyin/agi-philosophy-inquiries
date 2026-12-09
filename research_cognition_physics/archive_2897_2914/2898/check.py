"""Neutral-pair readouts inferred from the splitting of three degenerate positive mass pairs."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def mass(x, r, k):
    d = math.sqrt(1-r*r)
    f = 1 + k*(x*x-1)/2
    return np.array([[r*x*x,d*x],[d*x,-r*f]], dtype=complex)


def slope_weights(lo, hi, r):
    d2 = 1-r*r
    a = (lo+hi-4)/(2*r*r)
    g = hi-lo
    # In the positive-mass Takagi basis the real part of the Yukawa is H'/2.
    # Expanding |k|^2 algebraically avoids a square root near a real response.
    total = 2+2*r*r+(g*g/4+r*r*(-r*r*a*a+4*a-4))/d2
    scalar = (lo*lo+hi*hi)/4
    return a, total, scalar


def finite_interval(eigen_estimate, epsilon, r):
    l, u = map(float, eigen_estimate)
    amin = (l+u-2*epsilon-4)/(2*r*r)
    amax = (l+u+2*epsilon-4)/(2*r*r)
    gmin = max(0, u-l-2*epsilon)
    gmax = u-l+2*epsilon
    def poly(a):
        return -r*r*a*a+4*a-4
    candidates = [poly(amin), poly(amax)]
    if amin <= 2/(r*r) <= amax:
        candidates.append(poly(2/(r*r)))
    d2=1-r*r
    lower = 2+2*r*r+(gmin*gmin/4+r*r*min(candidates))/d2
    upper = 2+2*r*r+(gmax*gmax/4+r*r*max(candidates))/d2
    return max(0,lower),upper


def compute():
    c=read("inputs.json")
    masses=np.array(read(c["masses"])["light_neutral_masses_eV"])
    r=read(c["material"])["minimum_worst_majorana_fraction"]
    v=read(c["old_width"])["vev_from_same_weak_scale_GeV"]
    mh=c["higgs_mass_GeV"]
    gate=read(c["old_gate"])
    old=read(c["old_late"])
    bound=read(c["gate_bound"])
    n=c["parent_y"]
    j,z=c["daughter_yz"]
    row=next(b for b in gate["rows"] if (b["n"],b["j"],b["z"])==(n,j,z))
    dx=c["background_x_step"]
    obs_err=c["mass_squared_error_over_vacuum_mass_squared"]
    h2=c["squared_mass_operator_second_derivative_bound"]
    eps=h2*dx/2+2*obs_err/dx
    lx,ly,lz=c["box_lengths_over_inverse_higgs_mass"]
    t=c["time_over_inverse_higgs_mass"]
    q=2*math.pi/ly
    omega=math.hypot(1,n*q)
    vol=lx*ly*lz
    mu5=row["expected_mode_number"]
    d=math.sqrt(1-r*r)
    mean9=old["ninth_occupation_moment_upper"]

    def case(ks):
        blocks=[]
        width=0.
        width_lo=width_hi=0.
        prob=0.
        p_lo=p_hi=0.
        trace_hi=0.
        for m,k in zip(masses,ks):
            m0=mass(1.,r,k)
            dm=np.array([[2*r,d],[d,-r*k]],complex)
            ddm=np.diag([2*r,-r*k])
            hprime=dm.conj().T@m0+m0.conj().T@dm
            slopes=np.linalg.eigvalsh(hprime)
            a, F, S=slope_weights(*slopes,r)
            P=F-S
            assert P>=-1e-13 and abs(a-k.real)<1e-12
            assert abs(F-np.linalg.norm(dm,"fro")**2)<1e-12
            assert abs(np.ptp(slopes)**2-4*r*r*((2-a)**2+(1-r*r)*k.imag**2))<1e-13
            mb=mass(1+dx,r,k)
            endpoint=np.linalg.eigvalsh(mb.conj().T@mb)
            hats=(endpoint-1)/dx
            # Valid for the witness throughout this small interval by triangle bounds.
            dm_bound=np.linalg.norm(dm,2)+dx*np.linalg.norm(ddm,2)
            m_bound=1+dx*dm_bound
            h2_witness=2*(dm_bound**2+m_bound*np.linalg.norm(ddm,2))
            assert h2_witness < h2
            assert np.max(np.abs(slopes-hats)) < eps
            f_lo,f_hi=finite_interval(hats,eps,r)
            assert f_lo <= F <= f_hi
            y2=(m*1e-9/v)**2
            trace_hi += y2*f_hi
            mu=m*1e-9/mh
            beta=math.sqrt(1-4*mu*mu)
            factor=mh*y2/(16*math.pi)
            width+=factor*(S*beta**3+P*beta)
            width_lo+=factor*f_lo*beta**3
            width_hi+=factor*f_hi*beta
            e1=math.sqrt((j*q)**2+(z*2*math.pi/lz)**2+mu*mu)
            e2=math.sqrt(((n-j)*q)**2+(z*2*math.pi/lz)**2+mu*mu)
            ss=(e1+e2)**2-(n*q)**2
            dd=e1+e2-omega
            weight=mu5*t*t*np.sinc(t*dd/(2*math.pi))**2*2*y2/(8*omega*e1*e2*vol)
            prob+=weight*((ss-4*mu*mu)*S+ss*P)
            p_lo+=weight*(ss-4*mu*mu)*f_lo
            p_hi+=weight*ss*f_hi
            blocks.append(dict(mass_eV=m,slopes=slopes.tolist(),one_sided_estimate=hats.tolist(),
                               normalized_trace=F,scalar_weight=S,pseudoscalar_weight=max(P,0),
                               finite_trace_interval=[f_lo,f_hi],witness_curvature_upper=h2_witness))
        K=math.sqrt(trace_hi*bound["allowed_zero_total_daughter_vectors"]/vol)
        rem=(2*math.sqrt(2)*K*t)**3*math.sqrt(mean9)/6
        margin=c["rounding_relative_margin"]
        tag=[(max(0,math.sqrt(p_lo)*(1-margin)-rem))**2,(math.sqrt(p_hi)*(1+margin)+rem)**2]
        assert tag[0] <= prob <= tag[1] and width_lo*(1-margin) <= width <= width_hi*(1+margin)
        return dict(blocks=blocks,neutral_width_GeV=width,inclusive_tag_leading=prob,
                    certified_width_interval_GeV=[width_lo*(1-margin),width_hi*(1+margin)],
                    cubic_amplitude_remainder=rem,certified_tag_interval=tag)

    result={key:case(ks) for key,ks in
            [("A",[0j]*3),("B",[2+0j]*3),("complex",[complex(*x) for x in c["sterile_response_witness"]])]}
    for key,field in [("A","constant_sterile_two_neutral_width_GeV"),("B","higgs_generated_sterile_two_neutral_width_GeV")]:
        assert math.isclose(result[key]["neutral_width_GeV"],read(c["old_width"])[field],rel_tol=1e-12)
        assert math.isclose(result[key]["inclusive_tag_leading"],
                            old["models"][key]["leading_inclusive_tag_probability"],rel_tol=1e-12)
    return dict(slope_error_bound=eps,cases=result)


def equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=4e-9,abs_tol=1e-60)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    res=compute()
    if parser.parse_args().check:
        assert equal(res,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print("2898 neutral mass slopes, partial width and same-box inclusive gate passed")
