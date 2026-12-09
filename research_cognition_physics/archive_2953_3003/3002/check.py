"""Arrival and mechanical impulse for one mobile carrier on the two physical loops."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def singlet(i, j):
    # Three ordered doublets: signal, A, B.
    basis = np.arange(8).reshape((2, 2, 2))
    permuted = basis.swapaxes(i, j).ravel()
    return (np.eye(8)-np.eye(8)[permuted])/2


def seam(j):
    w = np.zeros((12,12),complex)
    ps = singlet(0,j)
    w[:8,:8] = ps + 1j*(np.eye(8)-ps)
    w[8:,8:] = -1j*np.eye(4)
    return w


def load_h(cfg, slope):
    h=np.zeros((60,60),complex)
    dh=np.zeros_like(h)
    for (s,d),w in zip(read(HERE/cfg["graph"])["bonds"],[np.eye(12),np.eye(12),seam(1),
                                                           np.eye(12),np.eye(12),seam(2)]):
        fr=slice(12*s,12*s+12)
        to=slice(12*d,12*d+12)
        h[to,fr], h[fr,to] = -w,-w.conj().T
        if [s,d] == cfg["strain_edge"]:
            dh[to,fr],dh[fr,to] = -slope*w,-slope*w.conj().T
    assert abs(np.linalg.norm(dh,2)-slope)<1e-12
    return h, dh


def incident(n, exp_beta_j, site):
    p=exp_beta_j/(3+exp_beta_j)
    q=0.25+(p-0.25)*math.sin(n*math.pi/4)**2
    sing=np.array([0,1,-1,0.])/math.sqrt(2)
    ps=np.outer(sing,sing)
    rho=q*ps+(1-q)*(np.eye(4)-ps)/3
    return q,np.kron(np.diag([int(k==site) for k in range(5)]),np.kron(np.eye(3)/3,rho))


def eigenstep(h,T):
    en,v=np.linalg.eigh(h)
    u=(v*np.exp(-1j*T*en))@v.conj().T
    return en,v,u


def unpack(z):
    return [float(z.real),float(z.imag)]


def core(cfg):
    src=read(HERE/cfg["source_check"])["experiments"]
    old=read(HERE/cfg["single_edge_response"])
    slope=old["hopping_slope"]
    h0,dh=load_h(cfg,slope)
    mid=h0+cfg["strain_centre"]*dh
    source=cfg["emitter"]
    rec=cfg["receivers"]
    prior=read(HERE/cfg["writer"])
    assert cfg["clock_windows"] == prior["times"] and old["pointer_half_separation"] == cfg["pointer_half_separations"][0]
    projections={str(k):np.kron(np.diag([int(i==k) for i in range(5)]),np.eye(12)) for k in rec}
    projections["all"]=np.eye(60)
    data={}
    for tau in cfg["clock_windows"]:
        en,v,um=eigenstep(mid,tau)
        d=en[:,None]-en[None,:]
        kernel=tau*np.exp(0.5j*tau*d)*np.sinc(tau*d/(2*np.pi))
        integ= -v @ (kernel*(v.conj().T@dh@v)) @ v.conj().T
        sab=np.outer([0,1,-1,0.],[0,1,-1,0.])/2
        docked=np.kron(np.diag([1,0,0,0,0]),np.kron(np.eye(3),sab))
        rival_dh=cfg["two_docked_seams_rival_slope"]*docked
        rival_force= -v @ (kernel*(v.conj().T@rival_dh@v)) @ v.conj().T
        # Orbit derivative test is separate from the integrated-force calculation.
        eps=1e-4
        pair=[eigenstep(mid+sgn*eps*dh,tau)[2] for sgn in (-1,1)]
        np.testing.assert_allclose(um.conj().T@(pair[1]-pair[0])/(2j*eps),integ,atol=4e-10)
        arms={h:[eigenstep(mid+sgn*h*dh,tau)[2] for sgn in (-1,1)] for h in cfg["pointer_half_separations"]}
        for n in cfg["write_contacts"]:
            q,rho=incident(n,cfg["exp_beta_J"],source)
            assert abs(q-src[f'{cfg["exp_beta_J"]},{n}']["q_AB"])<1e-14
            out={}
            for port,pj in projections.items():
                eff=um.conj().T@pj@um
                val=np.trace(rho@eff).real
                impulse=np.trace(rho@(eff@integ+integ@eff)).real/2
                signals={}
                for hh,(umin,uplus) in arms.items():
                    z=np.trace(rho@umin.conj().T@pj@uplus)
                    pa,pb=[np.trace(rho@u.conj().T@pj@u).real for u in (umin,uplus)]
                    y_plus=(pa+pb+2*z.imag)/4
                    y_minus=(pa+pb-2*z.imag)/4
                    assert min(y_plus,y_minus)>-1e-11
                    remainder=(2*tau*slope)**3*hh**2/12
                    assert abs(z.imag/(2*hh)-impulse)<remainder+2e-11
                    signals[str(hh)]={"coherence":unpack(z),"signed_y":float(z.imag),
                                       "joint_plus_minus": [float(y_plus),float(y_minus)],
                                       "impulse_secant_remainder_bound":remainder}
                out[port]={"arrival":float(val),"signed_impulse":float(impulse),"pointer":signals}
            data[f"{tau},{n}"]={"q_AB":q,"observable":out,
                                "added_impulse_if_both_docked_contacts_have_extra_slope":
                                float(np.trace(rho@rival_force).real)}
    return data


def calculate(cfg):
    out=core(cfg)
    T=cfg["late_holdout"]
    slope=read(HERE/cfg["single_edge_response"])["hopping_slope"]
    inherited=read(HERE/cfg["writer"])["contract"]
    cm=cfg["pointer_common_residual_norm"]
    dq=inherited["source_singlet_probability_halfwidth"]+2*inherited["exchange_pulse_angle_halfwidth"]
    dr=inherited["per_preparation_trace_distance_other"]
    dt=inherited["clock_error_in_hbar_over_t"]
    h=cfg["pointer_half_separations"][-1]
    # Common perturbations can change the differential unitary only in the term of order h.
    # With F=-dH and identical additive error along the two arms, the ordinary
    # operator bound can be tightened only for the unconditional echo (P=I).
    err_h=4+0.15*slope+cm
    other_force_err=(2*dr*T*slope + T*cfg["generator_derivative_norm_uncertainty"]+
                     T*T*slope*cm+(slope+cfg["generator_derivative_norm_uncertainty"])*dt +
                     T*T*slope*(slope+cfg["generator_derivative_norm_uncertainty"])*cfg["mechanical_position_halfwidth"]+
                     cfg["mechanical_impulse_readout_halfwidth"])
    arm_diff_error=cfg["pointer_difference_residual_norm"]
    other_echo_err=(2*dr*2*h*T*slope + 2*h*slope*T*T*cm + T*arm_diff_error+
                    2*h*slope*dt + cfg["joint_y_systematic"]+cfg["joint_y_sampling"])
    # Per-click projector does not commute with common errors, even at h=0 the
    # imaginary part cancels; the asymmetric part is bounded by ||U+ - U-||.
    other_joint_err=(2*dr*2*h*T*slope + 6*h*slope*T*T*cm + T*arm_diff_error+
                     2*h*slope*dt*(1+2*T*err_h) + cfg["joint_y_systematic"]+cfg["joint_y_sampling"])
    other_arrival_err=dr+(T*cm+err_h*dt)+inherited["other_readout_systematic_halfwidth"]+inherited["sampling_halfwidth"]
    aa=out[f"{T},0"]["observable"]
    bb=out[f"{T},2"]["observable"]
    diffs={k:{"arrival":bb[k]["arrival"]-aa[k]["arrival"],
              "mechanical_or_joint":bb[k]["signed_impulse"]-aa[k]["signed_impulse"],
              "Y_difference":bb[k]["pointer"][str(h)]["signed_y"]-aa[k]["pointer"][str(h)]["signed_y"]}
           for k in aa}
    n=math.ceil(2*math.log(2*cfg["joint_settings"]/cfg["joint_family_error"])/cfg["joint_y_sampling"]**2)
    Dq=out[f"{T},2"]["q_AB"]-out[f"{T},0"]["q_AB"]
    limits={}
    for k,d in diffs.items():
        limits[k]={"direct_arrival":other_arrival_err+dq*abs(d["arrival"])/Dq,
                   "finite_pointer_Y":(other_echo_err if k=="all" else other_joint_err)+dq*abs(d["Y_difference"])/Dq}
    force_err=other_force_err+dq*abs(diffs["all"]["mechanical_or_joint"])/Dq
    assert 2*force_err<abs(diffs["all"]["mechanical_or_joint"])
    assert 2*limits["3"]["finite_pointer_Y"]<abs(diffs["3"]["Y_difference"])
    assert 2*limits["all"]["finite_pointer_Y"]<abs(diffs["all"]["Y_difference"])
    assert 2*limits["4"]["finite_pointer_Y"]>abs(diffs["4"]["Y_difference"])
    return {"rows":out,"late_two_write_minus_zero":diffs,
            "contract_per_setting":{"by_port":limits,"direct_total_impulse":force_err,
                                    "signed_y_shots_per_setting":n}}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=6e-11,abs_tol=8e-12)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    modes=cli.add_mutually_exclusive_group()
    modes.add_argument("--write",action="store_true")
    modes.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=calculate(read(HERE/"inputs.json"))
    p=HERE/"results.json"
    if args.write:
        p.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    elif not matches(result,read(p)):
        raise SystemExit("3002 results do not match stored observables")
    else:
        print("3002 arrival, integrated impulse and two-arm joint readings verified")
