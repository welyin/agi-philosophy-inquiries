"""Actual heat records, evolved canonical mode and bounded-alphabet entropy stability."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def entropy(p):
    return -sum(x*math.log(x) for x in p if x>0)


def binary(q):
    return -q*math.log(q)-(1-q)*math.log1p(-q) if 0<q<1 else 0


def continuity(delta, size):
    return delta*math.log(size)+(1+delta)*binary(delta/(1+delta))


def flagged_information(nu, b, weights, signs):
    r=1/(nu+.5)
    p=r*math.exp(-r*b)
    q=p*(1-r+r*r*b)
    x=p*r*math.sqrt(b)
    def block_entropy(sign):
        gap=math.hypot(p-q,2*sign*x)
        return entropy([(p+q+gap)/2,(p+q-gap)/2])
    return block_entropy(0)-sum(prob*block_entropy(sign) for prob,sign in zip(weights,signs))


def evaluate():
    cfg=read("inputs.json")
    area=read(cfg["area_port"])
    a0=read(cfg["area_results"])
    heat=read(cfg["transactions"])
    weak=read(cfg["weak_gate"])
    dt=cfg["time"]
    src=read(area["operation"])
    ly=read(area["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"][1]
    lz=read(area["normal"])["normal_length_in_inverse_mass"]
    ny,nz=area["ny_cut"],area["nz_cut"]
    n,j=np.arange(ny+1),np.arange(nz+1)
    w=src["width"]
    weights=np.where(n==0,1,2)*np.sinc(n*w/ly)**8/((151/315)*ly/w)*(2*(n%2))
    d=area["plateau_indicator_length"]/lz
    bz=np.where(j==0,1,2)*(d*np.sinc(j*d)*np.sinc(j*area["box_width"]/lz)**4)**2
    wy=np.hypot(1,2*np.pi*n/ly)
    omega=np.hypot(wy[:,None],2*np.pi*j/lz)
    cc, ss=np.cos(dt*wy),np.sin(dt*wy)
    direct=omega@bz
    inv=(1/omega)@bz
    G=float(np.sum(weights)*np.sum(bz))
    Hq=float(weights @ (cc**2*inv+(ss/wy)**2*direct))
    Hp=float(weights @ ((ss*wy)**2*inv+cc**2*direct))
    Hc=float(weights @ (cc*ss*(wy*inv-direct/wy)))
    determinant=Hq*Hp-Hc**2
    nu=math.sqrt(determinant)/(2*G)
    amplitude2=nu*d*d*Hq/(4*determinant)
    tolerance=2*a0["probe_form_tail_bound"]+4*a0["floating_allowance"]
    det_lo=(Hq-tolerance)*(Hp-tolerance)-(abs(Hc)+tolerance)**2
    det_hi=(Hq+tolerance)*(Hp+tolerance)-max(abs(Hc)-tolerance,0)**2
    nu_lo=math.sqrt(det_lo)/(2*(G+tolerance))
    nu_hi=math.sqrt(det_hi)/(2*(G-tolerance))
    b_lo=nu_lo*d*d*(Hq-tolerance)/(4*det_hi)
    b_hi=nu_hi*d*d*(Hq+tolerance)/(4*det_lo)
    input_error=max(nu-nu_lo,nu_hi-nu)+max(math.sqrt(amplitude2)-math.sqrt(b_lo),math.sqrt(b_hi)-math.sqrt(amplitude2))
    assert nu_lo>.5
    contrast=math.exp(-Hp)*math.sin(d)
    v_lower=math.exp(-(Hp+tolerance))*math.sin(d)
    rows={}
    delta=max(m["windows"]["8"]["vacuum_blind_scalar_control_half_trace_upper"] for m in weak["models"].values())
    delta_all=max(m["windows"]["8"]["full_state_and_any_POVM_half_trace_upper"] for m in weak["models"].values())
    response_lower=v_lower-2*delta
    writer=read("../2882/results.json")
    V=writer["vacuum_variance"]+writer["omitted_normalized_weight_bound"]+2e-12
    overlap=math.exp(-V/2)
    def global_entropy(t):
        return binary((1-math.sqrt(overlap**2+(1-overlap**2)*t*t))/2)
    # Global sign information uses the unitary on all matter, independent of the spatial readout.
    for label, case in heat["cases"].items():
        p=case["high_prob_release_idle_absorb"]
        means=case["sign_conditional_on_high_trit"]
        vals=np.array([-1.,0,1])
        avgY=float(vals@p)
        factor=float(vals@(np.array(p)*means))
        tally=3.2*contrast*factor
        err=.006
        qlower=3.2*response_lower*factor-2*3.2*err*(1+abs(avgY)+err)
        entropy_lower=flagged_information(nu,amplitude2,p,means)-continuity(input_error+delta,3)-2e-10
        gcap=global_entropy(0)-sum(pa*global_entropy(m) for pa,m in zip(p,means))
        assert entropy_lower>0 and qlower>0
        rows[label]=dict(conditional_means=means, linked_covariance=tally, reassigned_covariance=0,
                         covariance_certified_nominal_gap=qlower,
                         linked_single_pointer_information=math.log(2)-sum(pa*binary((1+contrast*m)/2) for pa,m in zip(p,means)),
                         linked_joint_probabilities=[[pa*(1-contrast*m)/2,pa*(1+contrast*m)/2] for pa,m in zip(p,means)],
                         analytic_flagged_mode_heat_info_lower=entropy_lower,
                         uniform_global_heat_info_upper=gcap+2e-10)
    sign_lower=flagged_information(nu,amplitude2,[.5,.5],[-1,1])-continuity(input_error+delta,2)-2e-10
    return dict(time=dt, G=G,Hq=Hq,Hp=Hp,Hc=Hc, spectral_form_error=tolerance,
                symplectic_eigenvalue=nu,displacement_occupation=amplitude2,
                Williamson_input_trace_uncertainty=input_error, response=contrast,response_lower=response_lower,
                certified_mode_sign_info_lower=sign_lower, sign_global_upper=global_entropy(0),
                branch_scalar_trace_error=delta, branch_neutral_and_scalar_trace_error=delta_all,
                scalar_chi_change_two_sign_max=continuity(delta,2),
                scalar_chi_change_heat_trit_max=continuity(delta,3),
                including_neutral_chi_change_two_sign_max=continuity(delta_all,2),
                including_neutral_chi_change_heat_trit_max=continuity(delta_all,3),
                end_pointer_mean_work_upper=a0["additional_probe_work_over_mass_upper"],
                end_pulse_compensation_upper=a0["probe_compensation_over_mass_upper"], cases=rows)


def check(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a: check(a[k],b[k])
    else: assert np.allclose(a,b,rtol=2e-8,atol=2e-14)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    out=evaluate()
    if p.parse_args().check: check(out,read("results.json"))
    else:(HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("2896 late heat-to-region records and signed Holevo continuity PASS")
