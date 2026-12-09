"""Screen a frozen source exactly and predict its self-consistent relaxation at large Z."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def module(name,relative):
    spec=importlib.util.spec_from_file_location(name,HERE/relative)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def poisson(r,j):
    """Free-space radial Coulomb kernel, including its exact infinite exterior."""
    h=r[0]
    shells=r*j
    w=h*(np.cumsum(r*shells)+r*(np.cumsum(shells[::-1])[::-1]-shells))
    return w/r


def frozen(r,j,stiff,z):
    """Tridiagonal screened Coulomb solve with w(0)=0 and w'=0 outside."""
    h=r[0]
    off=-z/h**2
    diag=stiff-2*off
    diag[-1]+=off
    rhs=r*j
    for i in range(1,len(r)):
        factor=off/diag[i-1]
        diag[i]-=factor*off
        rhs[i]-=factor*rhs[i-1]
    out=rhs.copy()
    out[-1]/=diag[-1]
    for i in range(len(r)-2,-1,-1):
        out[i]=(rhs[i]-off*out[i+1])/diag[i]
    return out/r


def study(model,ext,q,n,cfg):
    r,u,s,om=model.solve(q,cfg["box_radius"],n)
    state=(r,u,s,om)
    h=r[0]
    volume=4*math.pi*h*r*r
    E=ext.energy(r,u,s,om,1.)
    f,sig=u/r,s/r
    def charge_density(f,sigma,a):
        return 2*f*f*(a-sigma)+a*sigma*sigma
    j=charge_density(f,sig,1.)
    stiff=2*f*f+sig*sig
    y=poisson(r,j)
    A=volume@(y*j)
    B=volume@(stiff*y*y)
    source0=volume@j
    enclosed=4*math.pi*h*np.cumsum(r*r*j)
    d0=enclosed[-1]/(4*math.pi)
    w=y*r
    Agradient=4*math.pi/h*np.diff(np.r_[0.,w])@np.diff(np.r_[0.,w])
    assert abs(Agradient/A-1)<2e-10
    def query(step):
        energies=[]
        charges=[]
        for sign in [-1.,1.]:
            scale=1+sign*step*y
            u1,s1,om1=ext.solve_deformed(model,state,q,scale)
            energies.append(ext.energy(r,u1,s1,om1,scale))
            charges.append(volume@charge_density(u1/r,s1/r,scale))
        # a is actually depleted by y/Z, so the charge derivative carries a minus sign.
        return np.array([(sum(energies)-2*E)/step**2/2,
                         -(charges[1]-charges[0])/(2*step)])
    coarse,fine=(query(step) for step in cfg["external_amplitude_steps"])
    second,source1=(4*fine-coarse)/3
    assert abs(source1/(-A/2)-1)<6e-5
    rows=[]
    for Z in cfg["stiffnesses"]:
        dep=frozen(r,j,stiff,Z)
        D=r[-1]*dep[-1]
        charge=volume@(j-stiff*dep)
        E_delta=-.5*(volume@(j*dep))
        W=r*dep
        gradient=2*math.pi*Z/h*np.diff(np.r_[0.,W])@np.diff(np.r_[0.,W])
        exterior=2*math.pi*Z*D**2/cfg["box_radius"]
        matter=volume@(-j*dep+.5*stiff*dep**2)
        assert abs(E_delta-(gradient+matter))<2e-7
        assert math.isclose(4*math.pi*Z*D,charge,rel_tol=1e-8)
        first=E-A/(2*Z)
        improved=first+second/Z**2
        rows.append({"Z":Z,"full_energy_first_order_prediction":first,
            "full_energy_second_order_prediction":improved,
            "surface_D_from_energy_second_order_prediction":improved/(4*math.pi*Z),
            "full_flux_4piZD_from_independent_matter_linearization":source0+source1/Z,
            "frozen_exact_E":E+E_delta,"frozen_energy_shift":E_delta,
            "frozen_matter_energy_change":matter,"frozen_positive_ruler_gradient_energy":gradient,
            "frozen_exterior_energy_for_r_larger_than_R":exterior,
            "frozen_flux_4piZD":charge,"frozen_central_a":1-(4*dep[0]-dep[1])/3})
    return {"Q":q,"dr":h,"reference_energy":E,"reference_monopole":source0,
            "bare_monopole_D_times_Z":d0,"y_at_center":(4*y[0]-y[1])/3,
            "first_E_coefficient":-A/2,"first_flux_coefficient_from_matter":source1,
            "second_E_coeff_if_matter_frozen":B/2,"second_E_coeff_after_matter_response":second,
            "quadrature_confirmed_exterior_part_of_A":4*math.pi*d0*d0/cfg["box_radius"],
            "two_clamped_difference_checks":np.array([coarse,fine]).tolist(),"predictions":rows}


def close(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-6,abs_tol=3e-7)


def compare_reference(sets,reference):
    measured={(row["bar_Q"],row["Z"]):row for row in reference["mesh_results"][-1]["samples"]}
    out=[]
    for entry in sets:
        for row in entry["predictions"]:
            main=measured[entry["Q"],row["Z"]]
            e=main["E"]
            first=row["full_energy_first_order_prediction"]-e
            second=row["full_energy_second_order_prediction"]-e
            assert abs(second)<abs(first)
            assert row["frozen_exact_E"]>e
            out.append({"Q":entry["Q"],"Z":row["Z"],"full_three_field_E":e,
                        "full_three_field_tail_charge":main["tail_charge"],"full_three_field_D":main["D"],
                        "first_order_energy_minus_full":first,"second_order_energy_minus_full":second,
                        "frozen_energy_minus_full":row["frozen_exact_E"]-e,
                        "predicted_D_second_order_minus_full":row["surface_D_from_energy_second_order_prediction"]-main["D"]})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    old=module("old3308",cfg["matter_profiles"])
    ext=module("clamped3320",cfg["clamped_external_solver"])
    data={"by_mesh_then_charge":[[study(old,ext,q,n,cfg) for q in cfg["charges"]] for n in cfg["intervals"]]}
    # All predictions above are made before reading the self-consistent run.
    reference=json.loads((HERE/"results.json").read_text(encoding="utf-8"))
    data["comparison_to_independently_solved_three_field_branch"]=compare_reference(data["by_mesh_then_charge"][-1],reference)
    # The two radial frozen sources on this mesh have disjoint supports at this separation.
    rsep=cfg["two_body_separation"]
    assert rsep>2*cfg["box_radius"]
    product=math.prod(entry["reference_monopole"] for entry in data["by_mesh_then_charge"][-1])
    data["cross_energy_two_disjoint_balls_first_order"]=[
        {"Z":z,"r":rsep,"cross_energy":-product/(4*math.pi*z*rsep),
         "signed_radial_force":-product/(4*math.pi*z*rsep**2)}
        for z in cfg["stiffnesses"]]
    path=HERE/"independent_results.json"
    if p.parse_args().check:
        assert close(data,json.loads(path.read_text(encoding="utf-8")))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: free Coulomb kernel, frozen screening ledger, clamped curvature and flux derivative")
