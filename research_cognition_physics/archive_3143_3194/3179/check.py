"""Rank-two geometric actuator, separately checked by explicit capacitance inversion."""
import argparse
import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
D=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
O=json.loads((HERE/D["old_circuit"]).read_text(encoding="utf-8"))
spec=importlib.util.spec_from_file_location("cap3178",HERE/D["old_solver"])
old=importlib.util.module_from_spec(spec)
policy=sys.dont_write_bytecode
try:
    sys.dont_write_bytecode=True
    spec.loader.exec_module(old)
finally:
    sys.dont_write_bytecode=policy
UNIT_H=6.62607015e-34
CHARGE=1.602176634e-19
EPSILON=8.8541878188e-12


def charge_config(park):
    rows=[]
    eye=np.eye(4)
    for i in range(4):
        for j in range(4):
            rows.append(-2*eye[i]+3*eye[j]-(eye[0] if park=="node0" else 0))
    return np.array(rows)


def measure(setup,r,park):
    k0=old.kernel(setup)
    c=float(Fraction(old.assembly(k0)["edge_between_opposites"]))
    k0=k0.astype(float)
    c0=np.linalg.inv(k0)
    b=np.array([[1,0,-1,0],[0,1,0,-1]]).T
    ell=k0[0,0]-k0[0,2]
    hcoef=c*ell**2
    z=1-2*c*ell
    q=charge_config(park)
    vplus,vminus=(q@b).T
    first=hcoef/2*(vplus**2-vminus**2)
    second=-hcoef*z*(vplus**2+vminus**2)
    ra,im=old.oldpair.pair_matrix(r,0,O["gauge_charges"])
    fixed=(ra+1j*im)/old.oldpair.SCALE
    def matrix(x):
        upd=c*np.array([1/(1+x)-1,1/(1-x)-1])
        k=np.linalg.inv(c0+(b*upd)@b.T)
        scalar=np.array([hcoef*x/(1+z*x),-hcoef*x/(1-z*x)])
        assert np.max(abs(k-k0-(b*scalar)@b.T))<2e-14
        diag=np.einsum("ni,ij,nj->n",q,k,q)/2
        return fixed+np.diag(diag)
    def ground(x):
        return np.linalg.eigvalsh(matrix(x))[0]
    e,vec=np.linalg.eigh(matrix(0))
    g=vec[:,0]
    strengths=abs(vec.conj().T@(first*g))**2
    assert e[1]-e[0]>1e-7
    force=-np.sum(abs(g)**2*first)
    frozen=np.sum(abs(g)**2*second)
    polarization=-2*np.sum(strengths[1:]/(e[1:]-e[0]))
    stiff=frozen+polarization
    dx=float(Fraction(D["finite_difference_step"]))
    fd_force=-(ground(dx)-ground(-dx))/(2*dx)
    fd_stiff=(ground(dx)-2*e[0]+ground(-dx))/dx**2
    assert abs(force-fd_force)<3e-7 and abs(stiff-fd_stiff)<3e-5
    assert abs(np.vdot(g,first**2*g).real - sum(strengths))<1e-12
    lines=[]
    for gap,weight in zip(e[1:]-e[0],strengths[1:]):
        if lines and abs(lines[-1][0]-gap)<1e-7:
            lines[-1][1]+=weight
        else:
            lines.append([gap,weight])
    strongest_gap,strongest_weight=max(lines,key=lambda line:line[1])
    x=float(Fraction(D["pulse_relative_displacement"]))
    ep,vp=np.linalg.eigh(matrix(x))
    tau=D["exposure_hbar_over_t0"]
    state=vp@(np.exp(-1j*ep*tau)*(vp.conj().T@g))
    work=np.real(np.vdot(state,matrix(0)@state))-e[0]
    exc=1-abs(np.vdot(g,state))**2
    assert work>=-1e-13 and abs(np.vdot(state,state)-1)<1e-12
    # Inspected using an independently controlled single charge at island 0.
    unit_force= -hcoef/2
    geom_unit=UNIT_H*D["illustrative_t0_over_h_Hz"]/D["plate_baseline_gap_m"]
    cap=c*CHARGE**2/(UNIT_H*D["illustrative_t0_over_h_Hz"])
    def rounded(x):
        return round(float(x),9)
    return {"cdiag_e2_over_t0":rounded(c),"z":rounded(z),"hcoef":rounded(hcoef),
            "plate_square_side_um_if_SI_example":rounded(math.sqrt(cap*D["plate_baseline_gap_m"]/EPSILON)*1e6),
            "single_test_force_over_t0_per_g":rounded(unit_force),
            "single_test_force_aN_if_SI_example":rounded(unit_force*geom_unit*1e18),
            "mean_ground_force_over_t0_per_g":rounded(force),
            "rms_force_fluctuation_over_t0_per_g":rounded(math.sqrt(sum(strengths[1:]))),
            "frozen_stiffness_over_t0_per_gap_squared":rounded(frozen),
            "susceptibility_correction_same_units":rounded(polarization),"ground_stiffness_same_units":rounded(stiff),
            "combined_stiffness_for_registered_bare_support":rounded(
                stiff+D["illustrative_bare_support_stiffness_in_t0_per_g0_squared"]),
            "strongest_line_gap_t0":rounded(strongest_gap),
            "strongest_line_weight_force_units_squared":rounded(strongest_weight),
            "post_displacement_excitation_probability":rounded(exc),"actuator_work_left_in_matter_t0":rounded(work),
            "static_frozen_forces_00_02_01_11":{str(j):rounded(-first[j]) for j in [0,2,1,5]}}


def run():
    results={}
    for name,setup in O["networks"].items():
        results[name]={f"r{r}_{park}":measure(setup,r,park)
                       for r in D["face_angles"] for park in ["return","node0"]}
    for cases in results.values():
        assert all(abs(cases[f"r{r}_return"]["mean_ground_force_over_t0_per_g"])<1e-8 for r in D["face_angles"])
    return {"round":3179,"network":results,"working_empirical_reference":{
            "Yan_2014_gap_m":0.000381,"applied_sine_amplitude_V":0.8,
            "predicted_pressure_2omega_Pa":round(EPSILON*.8**2/(4*.000381**2),12),
            "published_calibration_effective_force_N":4.9e-10}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==result
        print("3179 OK: finite geometric inverse, differentiated spectral response and cyclic pulse work")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

