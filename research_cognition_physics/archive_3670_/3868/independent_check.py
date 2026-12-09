"""Centered heterodyne records and a same-sublattice, two-boson TOF holdout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def run(inp):
    # Same signal for either sublattice after a separate constant phase offset.
    base_phase=np.array([0.02,-0.04,0.03,0.08,-0.01,0.02])
    det_phase=np.array([0.11,1.21,-2.02])
    centered=[]
    for sign in (1,-1):
        traces=sign*np.exp(1j*(base_phase[None,:]+det_phase[:,None]))
        mean_ref=traces.mean(axis=1)
        centered.append(traces*np.conj(mean_ref/abs(mean_ref))[:,None])
    center_err=float(np.max(abs(centered[0]-centered[1])))
    assert center_err<1e-13
    # Two bosons with site basis |20>,|11>,|02>; both sites even.
    states={"plus":np.array([1.0,0.,1.])/math.sqrt(2),
            "minus":np.array([1.0,0.,-1.])/math.sqrt(2)}
    rhos={key:np.outer(v,v) for key,v in states.items()}
    rhos["incoherent"]=np.diag([0.5,0.,0.5])
    n1=np.diag([2,1,0]); n2=2*np.eye(3)-n1
    adag_b=np.diag([math.sqrt(2),math.sqrt(2)],k=1)
    k=2*np.pi*np.arange(180)/180
    s=k[:,None]+k[None,:]
    results={}
    for name,rho in rhos.items():
        one=np.array([[np.trace(rho@n1),np.trace(rho@adag_b)],
                      [np.trace(rho@adag_b.T),np.trace(rho@n2)]])
        assert np.allclose(one,np.eye(2))
        # Plane-wave pair POVM for equal envelopes in one reciprocal period.
        joint=(rho[0,0]+rho[2,2]+2*np.real(rho[0,2]*np.exp(1j*s)))/k.size**2
        assert np.min(joint)>-1e-14 and np.isclose(np.sum(joint),1)
        assert np.allclose(joint.sum(axis=1),np.full(k.size,1/k.size))
        ev=np.linalg.eigvalsh(rho)
        entropy=-sum(x*math.log(x) for x in ev if x>1e-12)
        results[name]={"imbalance_eigenvalue_for_pair":2,
            "one_body_matrix":one.tolist(), "entropy_over_kB":entropy,
            "two_atom_sum_momentum_cosine":float(np.sum(joint*np.cos(s)))}
    mass=inp["atomic_mass_approx_u"]*inp["u_kg_approx"]
    d=inp["phase_diagram_lattice_wavelength_nm"]*1e-9
    tof=inp["phase_diagram_tof_ms"]*1e-3
    fringe_um=1e6*inp["h_J_s"]*tof/(mass*d)
    width=inp["illustrative_gaussian_position_blur_um"]
    retention=math.exp(-(2*math.pi*width/fringe_um)**2)
    min_margin=math.cos(math.radians(inp["pilot_phase_bound_deg"]))-inp["complex_noise_to_signal_bound"]
    return {"centered_opposite_sign_records_max_difference":center_err,
        "pilot_signed_readout_margin_in_signal_units":min_margin,
        "two_particle_states":results,
        "chosen_even_site_separation_nm":d*1e9,
        "pair_sum_position_period_um":fringe_um,
        "max_rms_position_blur_um_for_target_retention":
            fringe_um*math.sqrt(-math.log(inp["target_pair_visibility_retention"]))/(2*math.pi),
        "pair_retention_at_design_blur":retention,
        "predicted_cosine_at_design_blur":{key:retention*v["two_atom_sum_momentum_cosine"] for key,v in results.items()}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    path=HERE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(path.read_text(encoding="utf-8")))
        print("3868 independent: phase reference, equal TOF marginals and opposite pair readouts verified.")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
