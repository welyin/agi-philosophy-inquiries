"""Unshifted oriented-link curl and a separate eigenstate calculation of the axial read."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("bonds",HERE.parent/"3680/independent_check.py")
bonds=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bonds)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def frequencies(p,b,lam):
    d=np.expm1(1j*p/b)
    zero=0j
    curl=np.array([[zero,-d[2],d[1]],[d[2],zero,-d[0]],[-d[1],d[0],zero]])
    magnet=np.diag(1+lam*abs(d)**2)
    kernel=curl.conj().T@magnet@curl
    np.testing.assert_allclose(kernel@d,np.zeros(3),atol=1e-17)
    eig=np.linalg.eigvalsh(kernel)
    assert abs(eig[0])<1e-13*eig[-1]
    return b*np.sqrt(eig[1:])


def strengths(m,b,w):
    outgoing=2*b*math.asin(math.sqrt(w*w-m*m)/(2*b))*np.eye(3)[0]
    h=bonds.hamiltonian(m,b,outgoing)
    _,frame=np.linalg.eigh(h)
    lower,upper=frame[:,:4],frame[:,4:]
    photon=2*b*math.asin(w/(2*b))*np.eye(3)[2]
    out=[]
    for e,f in itertools.product(np.eye(3)[:2],repeat=2):
        # Absorbing the first photon of energy w takes the internal frequency
        # from -w to zero for either ordering, even when |q| differs from w.
        mat=bonds.vertex(b,outgoing,(photon,e),(-photon,f))
        for q1,q2,e1,e2 in [(photon,-photon,e,f),(-photon,photon,f,e)]:
            v1=bonds.vertex(b,outgoing,(q1,e1))
            v2=bonds.vertex(b,outgoing+q1,(q2,e2))
            mat=mat+v2@np.linalg.solve(-bonds.hamiltonian(m,b,outgoing+q1),v1)
        out.append(float(np.linalg.norm(upper.conj().T@mat@lower)**2/2))
    return out


def calculate():
    cfg=read(HERE/"inputs.json")
    band=read(HERE/cfg["bands"])
    prior=read(HERE/cfg["stability"])
    m=band["reference_electron_mass_MeV"]
    qf=cfg["face_calibration_momentum_MeV"]
    qb=cfg["held_out_body_momentum_MeV"]
    u=np.array([1.,0.,0.])
    f=np.array([1.,1.,0.])/math.sqrt(2)
    d=np.ones(3)/math.sqrt(3)
    rows=[]
    for b in cfg["physical_hopping_MeV"]:
        for lam in cfg["lambda"]:
            fs=frequencies(qf*f,b,lam)
            body=frequencies(qb*d,b,lam)
            axis=frequencies(qb*u,b,lam)
            width=fs[1]-fs[0]
            # Invert numerically; this uses no closed form for the face or body poles.
            lo,hi=0.,1.
            for _ in range(50):
                mid=(lo+hi)/2
                pairs=frequencies(qf*f,b,mid)
                if pairs[1]-pairs[0]<width:
                    lo=mid
                else:
                    hi=mid
            fitted=(lo+hi)/2
            assert abs(fitted-lam)<1e-11
            assert max(body)-min(body)<1e-9
            predicted=frequencies(qb*d,b,fitted).mean()-axis.mean()
            assert abs(predicted-(body.mean()-axis.mean()))<1e-8
            slow=cfg["outgoing_trial_momentum_MeV"]
            eth=bonds.energy(m,b,(qb-slow)*d)+bonds.energy(m,b,slow*d)
            rows.append({"B_MeV":b,"lambda":lam,"face_separation_MeV":width,
                         "predicted_body_axis_separation_MeV":predicted,
                         "body_minus_pair_MeV":body.mean()-eth})
    four=[strengths(m,b,cfg["axial_photon_energy_MeV"]) for b in cfg["physical_hopping_MeV"]]
    qs=prior["stability_momentum_window_MeV"][1]
    sufficient=4*m*m*min(cfg["physical_hopping_MeV"])**2/qs**4
    return {"directional_reads":rows,"axial_spin_traces_per_copy":four,
            "positive_lambda_uniform_sufficient_stability_upper":sufficient}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            if k == "axial_spin_traces_per_copy":
                np.testing.assert_allclose(a[k], b[k], rtol=2e-9, atol=1e-17)
            else:
                compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=calculate()
    if check:
        compare(result,read(HERE/"independent_results.json"))
        print("3689 oriented incidence, calibrated poles and axial spin traces verified")
    else:
        print(json.dumps(result,indent=2))
