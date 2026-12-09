"""Bright-row reduction in a vertical-link gauge, and finite-time Taylor propagation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
M=np.arange(-2,3)
EYE=np.eye(5)
X=np.diag(M/2)
LINKS=.5*np.sqrt((2-M[:-1])*(3+M[:-1]))
J=np.diag(LINKS,1)+np.diag(LINKS,-1)
DIPOLE=np.kron(np.eye(2),X)


def hamiltonian(v,phi):
    # Row order: symmetric combination of outer rails, middle rail.
    h=v*np.diag(np.exp(-1j*phi*M))
    return np.block([[J,h.conj().T],[h,J]])


def matter(v,phi):
    h=hamiltonian(v,phi)
    levels,states=np.linalg.eigh(h)
    g,f=states[:,0],states[:,1]
    # The omitted antisymmetric outer row has EXACT eigenvalues -2,-1,0,+1,+2.
    rest=np.concatenate((levels[2:],np.arange(-2,3)))
    separation=float(min(min(abs(levels[0]-rest)),min(abs(levels[1]-rest)),levels[1]-levels[0]))
    return h,levels[0],levels[1],g,f,separation


def scaled_taylor(h,t,scale):
    # Material energies are small enough that a degree-22 Taylor step
    # followed by exact-identity squaring is adequate, without eigenmode time propagation.
    n=2**scale
    a=(-1j*t/n)*h
    power=np.eye(h.shape[0],dtype=complex)
    step=power.copy()
    for j in range(1,23):
        power=power@a/j
        step+=power
    radius=np.linalg.norm(a,2)
    one=math.exp(radius)*radius**23/math.factorial(23)
    global_bound=math.expm1(n*math.log1p(one))
    assert global_bound<1e-14
    for _ in range(scale):
        step=step@step
    return step,global_bound


def run(v,phi,cfg):
    h,e0,ef,g,f,window=matter(v,phi)
    omega=ef-e0
    coupling=cfg["meter_coupling"]
    t=cfg["exposure"]
    c=coupling*DIPOLE
    empty=np.zeros_like(h)
    joint=np.block([[h,c],[c,h+omega*np.eye(10)]])
    bare=np.block([[h,empty],[empty,h+omega*np.eye(10)]])
    interaction=joint-bare
    psi=np.concatenate((np.zeros(10),g))
    target=np.concatenate((f,np.zeros(10)))
    u,tail=scaled_taylor(joint,t,14)
    u2,_=scaled_taylor(joint,t,15)
    final=u@psi
    amp=abs(np.vdot(target,final))**2
    assert abs(amp-abs(np.vdot(target,u2@psi))**2)<2e-10
    norm=np.vdot(final,final).real
    assert abs(norm-1)<2e-10
    meter_loss=omega*np.vdot(final[:10],final[:10]).real
    material_gain=sum(np.vdot(q,h@q).real for q in (final[:10],final[10:]))-e0
    switching=-np.vdot(final,interaction@final).real
    assert abs(material_gain-meter_loss-switching)<8e-10 and abs(switching)<=coupling+1e-12
    return dict(v=v,phase=phi,dressed_gap=float(omega),dipole=float(abs(np.vdot(f,DIPOLE@g))),
                terminal_joint_probability=float(amp),min_target_clearance=window,
                any_meter_deexcitation=float(meter_loss/omega),mean_meter_loss=float(meter_loss),
                mean_material_gain=float(material_gain),mean_switching_work=float(switching),
                analytic_taylor_truncation=float(tail),joint_norm=float(np.linalg.norm(joint,2)))


def make():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    phi=cfg["oriented_loop_phase"]
    results=[]
    for v in cfg["vertical_frequencies"]:
        f=run(v,phi,cfg)
        m=run(v,-phi,cfg)
        ref=run(v,0,cfg)
        h=1e-5
        _,_,_,g1,f1,_=matter(v,h)
        sl=abs(np.vdot(f1,DIPOLE@g1))/h
        analytic=v/(1-4*v*v)
        assert abs(sl-analytic)<3e-8 and abs(f["terminal_joint_probability"]-m["terminal_joint_probability"])<2e-10
        assert ref["terminal_joint_probability"]<1e-18
        results.append(dict(field=f,opposite_spin_or_orientation=m,flat=ref,linear_slope=float(sl),
                            analytic_slope=analytic))
    # Bound in the ORIGINAL fixed apparatus gauge. Differentiating the
    # parameter-dependent transformed vertical gauge alone omits preparations and projectors.
    n=cfg["per_setting_all_launches"]
    fail=cfg["family_failure_budget"]
    shot=math.sqrt(math.log(2*6/fail)/(2*n))
    dh=6*cfg["independent_one_loop_phase_error"]+cfg["fixed_aggregate_free_plus_meter_operator_error"]
    total=(shot+2*cfg["exposure"]*dh+2*3.2*cfg["clock_error"]
           +2*cfg["initial_and_final_trace_or_effect_errors_each"])
    assert min(r["field"]["terminal_joint_probability"] for r in results)>2*total
    # f'' of asin diverges at unit sine; this work uses a separately selected small branch.
    p=(1+math.sin(phi))/2
    dp=9.e-8
    phase_box=[math.asin(2*(p-dp)-1),math.asin(2*(p+dp)-1)]
    return dict(positions=M.tolist(),results=results,bonferroni_shot_error=shot,
                combined_halfwidth=total,plaquette_meter_probability=p,
                phase_box_if_port_error_9em8=phase_box,
                initial_plaquette_shots_if_all_9em8_stat=math.ceil(math.log(2/.005)/(2*dp**2)))


def eq(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=3e-9)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    opts=cli.parse_args()
    data=make()
    dst=HERE/"independent_results.json"
    if opts.check:
        assert eq(data,json.loads(dst.read_text(encoding="utf8")))
        print("PASS: vertical-link gauge, bright/dark rows, all energy receipts, Taylor time evolutions")
    else:
        dst.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
