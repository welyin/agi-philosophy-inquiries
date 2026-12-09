"""CAR dimer stress and a separate all-charge twelve-site simulation after the clamp pulse."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PI=math.pi


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8-sig"))


def calibrated(theta,u):
    n=math.ceil(theta/(PI*(1-u/math.hypot(u,4.))))
    gap=u/(1-theta/(PI*n))
    return math.sqrt((gap-u)*(gap+u))/4, 2*PI*n/gap


def car_pair():
    bits=[sum(1<<x for x in occ) for occ in itertools.combinations(range(4),2)]
    kinetic=np.zeros((6,6))
    for j,b in enumerate(bits):
        for spin in [0,1]:
            for src,dst in [(spin,spin+2),(spin+2,spin)]:
                if not (b>>src)&1 or (b>>dst)&1:
                    continue
                before=(b & ((1<<src)-1)).bit_count()
                without=b^(1<<src)
                after=(without & ((1<<dst)-1)).bit_count()
                kinetic[bits.index(without|(1<<dst)),j]+=(-1)**(before+after)
    double=np.diag([float(b in (3,12)) for b in bits])
    s=np.zeros(6)
    s[bits.index(9)]=1/math.sqrt(2)
    s[bits.index(6)]=-1/math.sqrt(2)
    return kinetic,double,s


def propagator(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e))@v.conj().T


def pair_test(u,j,t,eta,slope,halfwidth):
    k,q,s=car_pair()
    h=-j*k+u*q
    energies,v=np.linalg.eigh(h)
    phase=(energies[:,None]-energies[None,:])*t/2
    integ=t*np.exp(1j*phase)*np.sinc(phase/PI)
    coeff=v.conj().T@s
    force=v.conj().T@(-eta*j*k-slope*q)@v
    impulse=float(np.vdot(coeff,(force*integ)@coeff).real)
    q_integral=float(np.vdot(coeff,((v.conj().T@q@v)*integ)@coeff).real)
    at=[]; details=[]
    for e in [-halfwidth,halfwidth]:
        je=j*math.exp(-eta*e)
        ue=u+e*slope
        state=propagator(-je*k+ue*q,t)@s
        pd=float(np.vdot(state,q@state).real)
        off_work=float(je*np.vdot(state,k@state).real)
        assert abs(off_work-ue*pd)<3e-12
        at.append(state)
        details.append(dict(double=pd,source_work_if_quenched_off=off_work))
    amplitude=np.vdot(at[0],at[1])
    return dict(impulse=impulse, integrated_double=q_integral, Y=float(amplitude.imag),
                secant=float(amplitude.imag/(2*halfwidth)),clamp_branches=details)


def gate(state,i,theta,u,eta,e=0.,slope=0.):
    # |x,y> = c†_(x,down)c_(y,up)|fully polarized>; x!=y retains the hole/doublon.
    j,t=calibrated(theta,u)
    j*=math.exp(-eta*e)
    ue=u+slope*e
    ix=[i,i+1]
    outside=[s for s in range(12) if s not in ix]
    ident=np.eye(2)
    flip=ident[::-1]
    h4=-j*np.kron(flip,ident)+j*np.kron(ident,flip)+np.diag([0,ue,ue,0])
    # Away from the active bond, charge excitations still accumulate their onsite phase.
    result=state*np.exp(-1j*u*t*(1-np.eye(12)))[:,:,None]
    for s in outside:
        result[ix,s]=np.exp(-1j*ue*t)*(math.cos(j*t)*ident+1j*math.sin(j*t)*flip)@state[ix,s]
        result[s,ix]=np.exp(-1j*u*t)*(math.cos(j*t)*ident-1j*math.sin(j*t)*flip)@state[s,ix]
    sub=np.ix_(ix,ix)
    result[sub]=(propagator(h4,t)@state[sub].reshape(4,-1)).reshape(2,2,-1)
    return result


def physical_rows(u,eta,slope,h,clock):
    outgoing=(1+1j)/2
    inside=(1-1j)/2*np.exp(-1j*clock)
    axes=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])/2
    inp=np.zeros((12,12,3),dtype=complex)
    for j in range(4):
        inp[2*j,2*j]=outgoing*axes[:,j]
        inp[2*j+1,2*j+1]=inside*axes[:,j]*np.exp(2j*PI*np.arange(3)/3)
    assert np.allclose(np.sum(abs(inp)**2,axis=(0,1)),1)
    late=[]
    routes=[3,2,1,4,3,5]
    rest=([(s,PI/3) for s in [2,4,6]]+[(s,PI) for s in routes[::-1]]+
          [(s+4,PI) for s in routes]+[(s,PI) for s in [4,6,8,10]]+
          [(s+4,PI) for s in routes[::-1]])
    for strain in [-h,h]:
        state=gate(inp,0,PI/3,u,eta,strain,slope)
        charge_at_gate=1-np.sum(np.abs(state[np.arange(12),np.arange(12)])**2,axis=0)
        for i,theta in rest:
            state=gate(state,i,theta,u,eta)
        charge_at_end=1-np.sum(np.abs(state[np.arange(12),np.arange(12)])**2,axis=0)
        assert np.allclose(charge_at_gate,charge_at_end,atol=4e-13)
        late.append(state)
    at_b=np.arange(8,12)
    return dict(Y=np.sum(late[0].conj()*late[1],axis=(0,1)).imag.tolist(),
                Y_joint_B=np.sum(late[0][at_b,at_b].conj()*late[1][at_b,at_b],axis=0).imag.tolist(),
                B_and_single=np.mean([np.sum(abs(st[at_b,at_b])**2,axis=0) for st in late],axis=0).tolist(),
                charge_error_final=[(1-np.sum(abs(st[np.arange(12),np.arange(12)])**2,axis=0)).tolist()
                                    for st in late])


def solve():
    cfg=read("inputs.json")
    u=read(cfg["finite_U"])["finite_onsite_U"]
    eta=read(cfg["original_bulk_elasticity"])["length_elasticity"]
    h=cfg["clamp_half_displacement_in_bond_strain"]
    j,t=calibrated(PI/3,u)
    rows={}
    for label,slope in [("flat",cfg["candidate_U_slope"]),("modified",cfg["comparison_U_slope"])]:
        by_width=[pair_test(u,j,t,eta,slope,h/k) for k in [1,2,4,8]]
        errors=[abs(v["secant"]-v["impulse"]) for v in by_width]
        assert all(b<a for a,b in zip(errors,errors[1:]))
        rows[label]=dict(singlet=by_width[0],secant_bias_across_halvings=errors,
                         on=physical_rows(u,eta,slope,h,PI/2),off=physical_rows(u,eta,slope,h,0))
    delta=rows["modified"]["singlet"]["impulse"]-rows["flat"]["singlet"]["impulse"]
    assert abs(delta+cfg["comparison_U_slope"]*rows["flat"]["singlet"]["integrated_double"])<1e-12
    separation=abs(rows["flat"]["on"]["Y"][0]-rows["modified"]["on"]["Y"][0])
    sys=(2*t*cfg["operator_norm_halfwidth_per_clamp_arm_during_gate"]
         +cfg["pointer_analysis_and_route_removal_bias"]+cfg["input_and_downstream_effect_bias"])
    assert separation>2*sys
    nmin=math.floor(2*math.log(2*cfg["simultaneous_settings"]/cfg["family_failure"])/(separation/2-sys)**2)+1
    # U(e)=U0+s e(1-e²/h²) agrees with the constant material at both full-width
    # clamp endpoints and the central Hamiltonian; slope at zero is still s.
    slope=cfg["comparison_U_slope"]
    half_probe=pair_test(u,j,t,eta,slope*(1-0.25),h/2)
    hidden=dict(same_full_width_Y=rows["flat"]["singlet"]["Y"],
                true_central_impulse=rows["modified"]["singlet"]["impulse"],
                max_abs_excursion_in_U=2*abs(slope)*h/(3*math.sqrt(3)),
                half_width_Y_hidden=half_probe["Y"],
                half_width_Y_constant=pair_test(u,j,t,eta,0,h/2)["Y"])
    return dict(materials=rows,loaded_material_separation=separation,systematic_halfwidth=sys,
                minimum_trials_for_disjoint_box_per_setting=nmin,adjacent_probe_time=t,
                midpoint_slope_counterexample=hidden)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--check",action="store_true")
    flags.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=solve()
    if args.write:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    elif not same(result,read("independent_results.json")):
        raise SystemExit("Independent persistent results differ")
    else:
        print("2989 CAR force spectrum, branch energy, twelve-site charge paths and exposure checked.")
