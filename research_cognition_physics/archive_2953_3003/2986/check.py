"""Exact-return finite-U exchange gates in the four-carrier ring; a physical three-state center test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = math.pi
IDENTITY = np.eye(4,dtype=complex)
UNIFORM = np.ones(4)/2
AXES = np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])/2


def read(name):
    return json.loads((HERE/name).read_bytes())


def primitive(i,j,angle,twist):
    root=(IDENTITY[:,i]-np.exp(1j*twist)*IDENTITY[:,j])/math.sqrt(2)
    return IDENTITY+np.expm1(1j*angle)*np.outer(root,root.conj())


def routed(i,j,angle,seam):
    if (i,j)==(0,3) and seam is not None:
        return [(i,j,angle,seam)]
    # Conjugate a physical nearest-neighbor gate by a tree permutation.
    moves=[(k,k+1,PI,0.) for k in range(i,j-1)]
    return moves+[(j-1,j,angle,0.)]+moves[::-1]


def inverse(word):
    return [(i,j,(2*PI-theta)%(2*PI),gamma) for i,j,theta,gamma in reversed(word)]


def protocol(seam):
    z=[]
    for theta,pairs in [(4*PI/3,[(0,2),(1,3)]),(2*PI/3,[(0,3),(1,2)])]:
        for i,j in pairs:
            z.extend(routed(i,j,theta,seam))
    x=[(2,3,PI,0.),(1,2,PI,0.)]
    return inverse(x)+inverse(z)+x+z


def total(word):
    value=IDENTITY.copy()
    for i,j,theta,gamma in word:
        value=primitive(i,j,theta,gamma)@value
    return value


def physical_cost(word,u,jmax,cfg):
    theta_max=PI*(1-u/math.sqrt(u*u+16*jmax*jmax))
    count=0
    duration=0.
    summed_error=cfg["integrated_error_during_idle_and_routing"]
    largest_doublon=0.
    angle_drift_extra=0.
    for i,j,theta,gamma in word:
        cycles=math.ceil(theta/theta_max)
        small=theta/cycles
        gap=u/(1-small/PI)
        hop=.25*math.sqrt((gap-u)*(gap+u))
        tau=2*PI/gap
        assert hop<=jmax+1e-10
        assert abs(((-np.exp(-.5j*u*tau))**cycles)-np.exp(1j*theta))<2e-12
        largest_doublon=max(largest_doublon,(4*hop/gap)**2)
        count+=cycles
        duration+=cycles*tau
        dh=2*cfg["onsite_U_readout_error"]+2*cfg["hopping_readout_error"]+cfg["unwanted_hamiltonian_norm_during_pulse"]
        summed_error+=cycles*(tau*dh+(2*u+2*jmax+dh)*cfg["clock_error_per_cycle"])
        if gamma:
            # Misalignment affects the full return projector once per compiled bond gate.
            static_angle_error=abs(np.sin(theta/2))*cfg["seam_angle_error"]
            summed_error+=static_angle_error
            angle_drift_extra+=cycles*tau*hop*cfg["seam_angle_error"]-static_angle_error
    shot=math.sqrt(math.log(2*cfg["simultaneous_settings"]/cfg["family_failure_rate"])/
                   (2*cfg["trials_per_setting"]))
    return dict(rabi_cycles=count,active_duration=duration,largest_intermediate_doublon_probability=largest_doublon,
                time_varying_angle_extra=angle_drift_extra,
                state_norm_error=summed_error,probability_halfwidth=summed_error+cfg["preparation_and_meter_bias"]+shot)


def solve(cfg):
    matter=read(cfg["carrier"])
    ring=read(cfg["ring"])
    radius=ring["reference_radius"]
    curvature=matter["chosen_holdout_K"]
    area=2*PI*radius*radius/(1+math.sqrt(1-curvature*radius*radius))
    zeta=np.exp(2j*PI/3)
    target=zeta*(IDENTITY-np.outer(UNIFORM,UNIFORM))+np.outer(UNIFORM,UNIFORM)
    results={}
    for label,gamma in [("tree",None),("positive_curvature_direct_seam",curvature*area),
                        ("reversed_seam",-curvature*area)]:
        word=protocol(gamma)
        op=total(word)
        assert np.linalg.norm(op.conj().T@op-IDENTITY)<2e-13
        if gamma is None:
            assert np.linalg.norm(op-target)<3e-13
        superposition=(UNIFORM+AXES[0])/math.sqrt(2)
        rows={}
        for name,psi in [("total_spin_2",UNIFORM),("axis_1",AXES[0]),("axis_2",AXES[1]),("axis_3",AXES[2]),
                         ("reference_superposition",superposition)]:
            final=op@psi
            overlap=np.vdot(psi,final)
            rows[name]=dict(spin2_after=float(abs(np.vdot(UNIFORM,final))**2),
                            real_interference=float((1+overlap.real)/2),
                            imag_interference=float((1+overlap.imag)/2))
        leak=max(0.,1-abs(np.vdot(UNIFORM,op@UNIFORM))**2)
        # Optimal encoded launch state is proportional to P1 C† |uniform>.
        back=op.conj().T@UNIFORM
        prepared=back-np.vdot(UNIFORM,back)*UNIFORM
        assert abs(np.vdot(prepared,prepared).real-leak)<2e-13
        results[label]=dict(probabilities=rows, worst_encoded_leak=float(leak),
            cost=physical_cost(word,matter["finite_onsite_U"],ring["reference_hopping"],cfg))
    settings=cfg["registered_probability_settings"]
    assert len(settings)==len(set(settings))==cfg["simultaneous_settings"]
    for setting in settings:
        label,observable,state=setting.split("/")
        assert observable in results[label]["probabilities"][state]
    err=results["tree"]["cost"]["probability_halfwidth"]+results["positive_curvature_direct_seam"]["cost"]["probability_halfwidth"]
    diff=results["positive_curvature_direct_seam"]["probabilities"]["total_spin_2"]["spin2_after"]
    assert 1-diff>err
    return dict(zeta_real=float(zeta.real),zeta_imag=float(zeta.imag),active_seam_angle=curvature*area,
                resolved_loss_margin=float(1-diff-err),
                time_varying_angle_loss_margin=float(1-diff-err-results["positive_curvature_direct_seam"]["cost"]["time_varying_angle_extra"]),
                protocols=results)


def compare(actual,saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for k in actual:
            compare(actual[k],saved[k])
    else:
        np.testing.assert_allclose(actual,saved,rtol=2e-10,atol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--write",action="store_true")
    choice.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=solve(read("inputs.json"))
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    else:
        compare(data,read("results.json"))
        print("2986 Hubbard return pulses, encoded three-state commutator and physical seam checked.")
