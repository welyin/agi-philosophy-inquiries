"""A common spatial-bond pulse and Pauli-blocked work in two mass sectors."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])


def pulse(params):
    j0,j1=params["space_bond_amplitudes"]
    jint=params["inner_bond_amplitude"]
    k=params["momentum"]
    s=2*math.sin(k)
    levels=np.linalg.eigvalsh(jint*(np.diag(np.ones(3),1)+np.diag(np.ones(3),-1)))
    masses=levels[levels>0]
    f0,f1=s*j0,s*j1
    duration=math.pi/math.hypot(masses[-1],f1)
    rows=[]
    for mass in masses:
        h0,h1=f0*X+mass*Z,f1*X+mass*Z
        eig,basis=np.linalg.eigh(h0)
        e0=eig[1]
        initial=basis[:,0]
        sea=np.outer(initial,initial)
        fock_full=np.eye(2)
        e1,v1=np.linalg.eigh(h1)
        evol=(v1*np.exp(-1j*e1*duration))@v1.T
        rho=evol@sea@evol.conj().T
        ref_work=(np.trace((rho-sea)@h0)).real
        force0=-s*np.trace((fock_full-sea)@X).real
        pair= (basis[:,1].conj()@rho@basis[:,1]).real
        expected=(mass*(f1-f0)/(e0*e1[1]))**2*math.sin(e1[1]*duration)**2
        assert abs(pair-expected)<2e-15
        assert abs(ref_work-2*e0*expected)<2e-14
        assert abs(e0*force0+s*f0)<2e-14
        # At the return time evaluate the two independent clamp strokes.
        ref_in=np.trace(sea@(h1-h0)).real
        ref_out=np.trace(rho@(h0-h1)).real
        assert abs(ref_work-ref_in-ref_out)<2e-14
        occupied_work=np.trace(fock_full@(h1-h0+h0-h1)).real
        rows.append({"mass":mass,"initial_energy_of_added_particle":e0,
                     "work_reference":ref_work,"work_with_tag_in_selected_pair":occupied_work,
                     "reference_pair_probability":pair,"reference_work_on_switch_in":ref_in,
                     "reference_work_on_switch_back":ref_out,
                     "net_work_with_tag_minus_reference":occupied_work-ref_work,
                     "tag_minus_reference_generalized_force_at_rest_setting":force0,
                     "force_times_particle_energy":e0*force0,
                     "tag_minus_reference_initial_frame_acceleration":params["dJ_dQ"]*force0/params["frame_mass"]})
    return {"duration_from_upper_gap":duration,"spatial_momentum_factor":s,"branches":rows}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=2e-13)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=pulse(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    p=HERE/"independent_results.json"
    if args.check:
        assert same(out,json.loads(p.read_text(encoding="utf8")))
        print("3408 two-mass common actuator, closed work and Pauli blocking verified.")
    else:
        p.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
