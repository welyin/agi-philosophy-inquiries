"""One-loop elastic and pole coefficients of the fixed-number four-state waveguide."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
WEIGHTS = np.array([[0,0,0,0],*np.eye(4),[1,1,0,0],[1,0,1,0],[1,0,0,1]])


def material(cfg,h):
    p=np.array(cfg["P"])
    q=np.array(cfg["Q_integer"])/np.linalg.norm(cfg["Q_integer"])
    axes=np.array([p,q])
    project=WEIGHTS@axes.T
    ordinary=(2+math.cos(h/4))*cfg["ring_hopping"]/8
    springs=[]
    fourth=[]
    for d in [1,-1]:
        counts=np.array([7-d]+[2+d]*4+[1-d]*3)
        weighted=counts*np.cos(h*(WEIGHTS@cfg["source_H"])/4)
        springs.append(cfg["ring_hopping"]/8*(project.T*weighted)@project)
        fourth.append(-cfg["ring_hopping"]/128*np.einsum("a,ai,aj,ak,al->ijkl",
                                                           weighted,project,project,project,project))
    np.testing.assert_allclose(np.mean(springs,axis=0),ordinary*np.eye(2),atol=1e-14)
    cell=np.diag([0.,0.,cfg["double_occupancy_cost"],cfg["double_occupancy_cost"]])
    cell[:2,2:]=-cfg["package_hopping"]
    cell[2:,:2]=-cfg["package_hopping"]
    energy,states=np.linalg.eigh(cell)
    strengths=[]
    for axis in range(2):
        contrast=(springs[0][axis,axis]-springs[1][axis,axis])/2
        O=np.array([contrast,-contrast,ordinary,-ordinary])
        strengths.append(abs(states.T@(O*states[:,0]))**2)
    strengths=np.array(strengths)
    assert max(np.max(strengths[:,0]),np.max(strengths[:,-1]))<1e-25
    return ordinary,np.mean(fourth,axis=0),energy[1:3]-energy[0],strengths[:,1:3]


def phonons(cfg, h, inertia, n, qsource=0, continuum=False):
    k,fourth,gaps,matrix_elements=material(cfg,h)
    # Shifted midpoint mesh for the integral. On a finite ring use the allowed momenta.
    momenta=2*np.pi*(np.arange(n)+(0.5 if continuum else 0.0))/n
    internal=2*np.abs(np.sin(momenta/2))
    speed=math.sqrt(k/inertia)
    omega=internal*speed
    weight=internal/(2*math.sqrt(k*inertia))
    strain_variance=np.mean(weight)
    external=2*abs(math.sin(qsource/2))
    extfreq=external*speed
    assert extfreq < min(gaps)
    difference_sq=4*np.sin((momenta-qsource)/2)**2
    loops=[]
    for gap in gaps:
        virtual=gap+omega
        loops.append(np.mean(weight*difference_sq*virtual/(virtual**2-extfreq**2)))
    direct=np.array([sum(fourth[r,r,s,s] for s in range(2)) for r in range(2)])*strain_variance/2
    shift=-matrix_elements*np.array(loops)
    full=direct+np.sum(shift,axis=1)
    loss=1-math.cos(h/4)
    asymptotic=(1.5*(100/101)*(1+math.cos(qsource)/3)*loss**2/0.1-loss/128)
    return {
        "strain_variance_per_polarization":float(strain_variance),
        "quartic_stiffness_corrections_P_Q":direct.tolist(),
        "integrals_low_high":list(loops),
        "exchange_stiffness_corrections_low_high_by_P_Q":shift.tolist(),
        "total_stiffness_corrections_P_Q":full.tolist(),
        "signed_P_minus_Q_stiffness_correction":float(full[0]-full[1]),
        "signed_fractional_speed_correction":float((full[0]-full[1])/(2*k)),
        "unperturbed_pole":extfreq,
        "signed_pole_frequency_shift":float(extfreq*(full[0]-full[1])/(2*k)),
        "large_inertia_signed_coefficient_over_variance":asymptotic,
        "actual_signed_coefficient_over_variance":float((full[0]-full[1])/strain_variance),
    }


def evaluate(cfg):
    _,fourth,gaps,strength=material(cfg,cfg["source_angles"][-1])
    np.testing.assert_allclose(gaps,[.1,10])
    c=math.cos(cfg["source_angles"][-1]/4)
    np.testing.assert_allclose(fourth[0,0,0,0],-(5+c)/64)
    np.testing.assert_allclose(fourth[1,1,1,1],-(2+c)/32)
    np.testing.assert_allclose(fourth[0,0,1,1],-1/32)
    records=[]
    n=cfg["integral_points"]
    for h in cfg["source_angles"]:
        for inertia in cfg["inertias"]:
            static=phonons(cfg,h,inertia,n,continuum=True)
            coarser=phonons(cfg,h,inertia,n//2,continuum=True)
            np.testing.assert_allclose(static["integrals_low_high"],coarser["integrals_low_high"],
                                       rtol=2e-11,atol=1e-15)
            assert np.sign(static["signed_P_minus_Q_stiffness_correction"])==np.sign(
                static["large_inertia_signed_coefficient_over_variance"])
            records.append({"h":h,"inertia":inertia,"static":static})
    n=cfg["propagation_sites"]
    propagation=[]
    for h in [cfg["source_angles"][0],cfg["source_angles"][-1]]:
        for idx in cfg["heldout_mode_indices"]:
            q=2*math.pi*idx/n
            val=phonons(cfg,h,cfg["inertias"][0],n,q)
            propagation.append({"h":h,"index":idx,"q":q,"pole":val})
    crossing=4*math.acos(1-.1/(256*(100/101)))
    reversals=[]
    for idx in cfg["dispersion_reversal_indices"]:
        q=2*math.pi*idx/n
        val=phonons(cfg,cfg["dispersion_reversal_h"],cfg["inertias"][-1],n,q)
        reversals.append({"index":idx,"q":q,"pole":val})
    assert reversals[0]["pole"]["signed_pole_frequency_shift"]>0>reversals[1]["pole"]["signed_pole_frequency_shift"]
    return {"exchange_gaps":gaps.tolist(),"positive_strengths_at_final_source":strength.tolist(),
            "fourth_PPPP_PPQQ_QQQQ_at_final_source":[fourth[0,0,0,0],fourth[0,0,1,1],fourth[1,1,1,1]],
            "large_inertia_first_nonzero_crossing_h":crossing,
            "thermodynamic_static":records,"finite_propagation":propagation,
            "same_source_wavelength_reversal_at_largest_I":reversals}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):
            compare(v,w)
    else:
        assert math.isclose(a,b,rel_tol=3e-10,abs_tol=2e-14),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    ret=evaluate(json.loads((BASE/"inputs.json").read_text(encoding="utf-8")))
    target=BASE/"results.json"
    if args.check:
        compare(ret,json.loads(target.read_text(encoding="utf-8")))
        print("3361 dynamical and static acoustic coefficients verified")
    else:
        target.write_text(json.dumps(ret,indent=2,allow_nan=False)+"\n",encoding="utf-8")
