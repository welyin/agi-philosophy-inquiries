from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
STATES = [(0,0,2),(0,1,1),(0,2,0),(1,0,1),(1,1,0),(2,0,0)]
N = np.array(STATES)
D = N[:,2]-N[:,0]
CENTER = N[:,1]/2
P = (N[:,1]==2).astype(float)
START = P.astype(complex)


def build(j,u,tilt):
    delta = (u+4*j*j/u)/2
    onsite = N @ np.array([delta/2-tilt,-delta/2,delta/2+tilt])
    interaction = u*np.sum(N*(N-1),axis=1)/2
    H = np.diag(onsite+interaction)
    for index,state in enumerate(STATES):
        for left,right in ((0,1),(1,2)):
            if state[left]:
                dest = list(state)
                dest[left]-=1
                dest[right]+=1
                other=STATES.index(tuple(dest))
                H[index,other]=H[other,index]=-j*math.sqrt(state[left]*(1+state[right]))
    return H


def propagator(values,vecs,t_ms):
    return (vecs*np.exp(-2j*np.pi*values*t_ms/1000)) @ vecs.T

def summary(j,u,tilt,ms):
    H = build(j,u,tilt)
    lam,vecs = np.linalg.eigh(H)
    T = propagator(lam,vecs,ms)
    psi = T@START
    prob = abs(psi)**2
    bare0 = (1-P)*psi
    bare1 = P*psi
    arm0,arm1 = T@bare0,T@bare1
    xstagger = 2*np.vdot(arm0,(1-2*CENTER)*arm1).real
    tagged_work = -2*np.vdot(bare0,H@bare1).real
    xwork_direct = 0.
    for sign in (-1,1):
        conditional = (arm0+sign*arm1)/math.sqrt(2)
        xwork_direct += sign*np.vdot(conditional,(1-2*CENTER)*conditional).real
    assert abs(xwork_direct-xstagger)<1e-12
    assert abs(abs(np.vdot(psi,psi))-1)<1e-12
    assert abs(np.vdot(START,H@START)-np.vdot(psi,H@psi))<1e-8
    delta=(u+4*j*j/u)/2
    kappa = math.sqrt(2)*j*j*sum(1/(a+s*tilt) for a in (delta,u-delta) for s in (-1,1))
    best=np.sort(np.argsort(vecs[2]**2)[-2:])
    gap=lam[best[1]]-lam[best[0]]
    return dict(occupations=prob.tolist(), odd_fraction=float(prob@CENTER),
                leakage=float(1-prob[2]-prob[3]),signed_dipole=float(prob@D),
                signed_joint=float(xstagger),tag_work_over_h_Hz=float(tagged_work),
                predicted_second_order_splitting_Hz=kappa,
                dominant_020_peak_gap_Hz=float(gap))


def box(cfg):
    # Batched eigenvectors; genuine bound between grid points via Duhamel.
    u0,du=cfg["source_U_Hz"]; j0,dj=cfg["source_J_Hz"]
    uu,jj = np.meshgrid(np.linspace(u0-du,u0+du,201),np.linspace(j0-dj,j0+dj,21))
    H=np.stack([build(j,u,cfg["source_tilt_Hz"]) for j,u in zip(jj.flat,uu.flat)])
    e,V=np.linalg.eigh(H)
    def evolve(t,ket):
        coeff=np.einsum("bik,bi->bk",V,ket)
        return np.einsum("bik,bk->bi",V,coeff*np.exp(-2j*np.pi*e*(t/1000)))
    states = np.broadcast_to(START,(len(H),6))
    pulse=cfg["pulse_ms"]
    p=evolve(pulse,states)
    arm0=evolve(pulse,p*(1-P))
    arm1=evolve(pulse,p*P)
    witness=2*np.sum(arm0.conj()*arm1*(1-2*CENTER),axis=1).real
    dipole=abs(p)**2@D
    trend=(abs(evolve(11,states))**2-abs(evolve(12,states))**2)@CENTER
    # Derivative in J includes the hopping operator (norm 2 sqrt 2)
    # plus the empirical-resonance stagger shift, and dH/dU includes
    # the doublon indicator (norm 1) and the stagger derivative.
    dH = ((2*math.sqrt(2)+4*(j0+dj)/(u0-du)) * dj/20
          + 1.5*du/200)
    def interval(x,r):
        return [float(np.min(x)-r),float(np.max(x)+r)]
    return {"odd11_minus_odd12":interval(trend,2*np.pi*.023*dH),
            "signed_dipole":interval(dipole,4*2*np.pi*(pulse/1000)*dH),
            "signed_joint":interval(witness,2*2*np.pi*(2*pulse/1000)*dH),
            "cell_generator_radius_Hz":dH, "grid_points":len(H)}


def calculate(cfg):
    u,du=cfg["source_U_Hz"]; j,dj=cfg["source_J_Hz"]
    tilt=cfg["source_tilt_Hz"]; ms=cfg["pulse_ms"]
    main=summary(j,u,tilt,ms)
    mirror=summary(j,u,-tilt,ms)
    assert np.allclose(main["occupations"],np.array(mirror["occupations"])[[5,4,2,3,1,0]])
    assert abs(mirror["signed_dipole"]+main["signed_dipole"])<1e-12
    H=build(j,u,tilt); values,vectors=np.linalg.eigh(H)
    rows=[]
    for t,obs,sd in cfg["comparison_rows_ms_population_sd"]:
        prob=abs(propagator(values,vectors,t)@START)**2
        prediction=float(prob@CENTER)
        rows.append(dict(time_ms=t,odd_population_model=prediction,
                         observed=obs,quoted_sd=sd,residual_over_width=(prediction-obs)/sd))
    bounds=box(cfg)
    assert bounds["odd11_minus_odd12"][0]>0
    last=rows[-1]; prior=rows[-2]
    observed_trend_min=last["observed"]-last["quoted_sd"]-prior["observed"]-prior["quoted_sd"]
    assert observed_trend_min>0
    eta=cfg["test_tag_error_max"]
    sep=2*math.sqrt(eta*(1-eta))
    assert bounds["signed_joint"][0]-cfg["error_total_joint_stat"]>sep
    torque_scale=cfg["mass_87Rb_kg"]*cfg["g_design"]*cfg["lattice_period_m"]
    sine=tilt*cfg["h_Js"]/torque_scale
    return {"order":STATES,"frozen_delta_Hz":(u+4*j*j/u)/2,
            "at_3ms":main,"signed_dipole_reverse":mirror["signed_dipole"],
            "conditional_bounds":bounds,"actual_table_check":rows,
            "measured_odd12_minus_odd11_lower_in_each_1width_box":observed_trend_min,
            "mechanical":{"COM_relative_center_m":cfg["lattice_period_m"]*main["signed_dipole"]/2,
                          "gravity_tilt_angle_deg":math.degrees(math.asin(sine)),
                          "atomic_anomalous_generalized_torque_about_center_Nm":
                          -torque_scale*math.sqrt(1-sine*sine)*main["signed_dipole"]},
            "feedback":{"mean_work_on_atoms_over_h_Hz":cfg["feedback_stagger_step_Hz"]*main["signed_joint"],
                        "mean_work_dephased_Hz":0.0,"separable_abs_witness_upper_if_tag_error_bounded":sep,
                        "predicted_min_abs_after_registered_error":bounds["signed_joint"][0]-cfg["error_total_joint_stat"]}}


def rounded_tree(x):
    if isinstance(x,dict):
        return {k:rounded_tree(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [rounded_tree(v) for v in x]
    if isinstance(x,(np.floating,float)):
        return float(f"{x:.9g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-tab",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_tab:
        raw=args.source_tab.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==cfg["source_tab_sha256"]
        rows=csv.reader(raw.decode("utf8").splitlines(),delimiter="\t")
        next(rows); next(rows)
        source=[list(map(float,row)) for row in rows]
        assert all(row in source for row in cfg["comparison_rows_ms_population_sd"])
    result=rounded_tree(calculate(cfg))
    dest=HERE/"results.json"
    if args.check:
        assert result==json.loads(dest.read_text(encoding="utf8"))
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3846 six-state cell, empirical trend, signed work and parameter boxes verified")
