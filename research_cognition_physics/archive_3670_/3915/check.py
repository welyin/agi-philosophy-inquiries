"""Four chronological conditional pulses with a continuous linear thermal bath."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_helper(path):
    spec=importlib.util.spec_from_file_location("face_tools",path)
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def average(z):
    """Integral of exp(z*u) on [0,1], including its removable singularity."""
    z=np.asarray(z, dtype=complex)
    small=np.abs(z)<1e-7
    out=np.empty_like(z)
    out[small]=1+z[small]/2+z[small]**2/6
    out[~small]=np.expm1(z[~small])/z[~small]
    return out


def derivative(z):
    if abs(z)<1e-6:
        return .5+z/3+z*z/8
    return (np.exp(z)-average(z))/z


def harmonics(amp, phi, cycles):
    hs={}
    for sign in (1,-1):
        wave=amp*np.exp(-1j*sign*(phi+np.pi*cycles))
        for step,scale in ((0,1),(-1,-.5),(1,-.5)):
            hs[sign*cycles+step]=wave*scale
    return hs


def response(f, c2, d, lifetime):
    width, spacing=d["duration_s"],d["center_delay_s"]
    cycles=round(width*d["carrier_Hz"])
    assert abs(width*d["carrier_Hz"]-cycles)<1e-10 and spacing>=width
    z=2j*np.pi*f*width - (0 if lifetime is None else width/(2*lifetime))
    shapes=[harmonics(d["early_strength"],0,cycles),harmonics(d["late_strength"],np.pi/2,cycles)]
    shapes+= [{k:-v for k,v in s.items()} for s in shapes]
    jmat=np.zeros((4,4,len(f)),complex)
    for j,shape in enumerate(shapes):
        for k in range(j):
            left=sum(c*average(z+2j*np.pi*n) for n,c in shape.items())
            right=sum(c*average(-z+2j*np.pi*n) for n,c in shapes[k].items())
            jmat[j,k]=c2*np.exp(z*(j-k)*spacing/width)*left*right
        # Ordered integration on the triangle for a pulse acting on itself.
        for n,cn in shape.items():
            for m,cm in shape.items():
                denom=2j*np.pi*m-z
                small=abs(denom)<1e-8
                term=np.empty_like(z)
                term[~small]=((1 if n+m==0 else 0)-average(z[~small]+2j*np.pi*n))/denom[~small]
                term[small]=derivative(2j*np.pi*(n+m))
                jmat[j,j]+=c2*cn*cm*term
    return jmat


def density(jmat, thermal):
    ordered_phase=jmat.imag.sum(axis=2)
    noise=np.einsum('abk,k->ab',jmat.real,thermal)
    paths=np.array([[a,b,a,b] for a in (0,1) for b in (0,1)])
    # Independently measurable one-qubit phases, with the other control off.
    locals_=np.array([s@ordered_phase@s for s in paths[[2,1]]])
    rho=np.empty((4,4),complex)
    for i,u in enumerate(paths):
        for j,v in enumerate(paths):
            diff=u-v
            dephase=diff@noise@diff
            angle=diff@ordered_phase@(u+v)-diff[:2]@locals_
            assert dephase > -1e-9
            rho[i,j]=np.exp(-dephase+1j*angle)/4
    assert np.allclose(rho,rho.conj().T)
    assert np.linalg.eigvalsh(rho).min()>-1e-9
    return rho


def pt(x):
    return x.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)


def run(config):
    # The analytic phase and the preselected witness below are for this protocol.
    if config["gate_order"] != ["A+", "B+", "A-", "B-"] or not math.isclose(
            config["probe_quadrature_rad"], math.pi/2, rel_tol=0., abs_tol=1e-14):
        raise ValueError("Changing the sequence requires recalibrating the joint witness")
    base=HERE/config["base"]
    helper=load_helper(HERE/config["base_program"])
    d=helper.read(base)
    dev=helper.read(base.parent/d["neutral"])
    f,c2=helper.spectrum(dev,d["z"])
    reference=np.array([1,1,1,np.exp(.2j)])/2
    eig,vec=np.linalg.eigh(pt(np.outer(reference,reference.conj())))
    witness=pt(np.outer(vec[:,0],vec[:,0].conj()))
    assert abs(eig[0]+math.sin(.1)/2)<1e-12
    pauli=[np.eye(2), np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]),
           np.diag([1,-1])]
    coeffs=[np.trace(witness @ np.kron(p,q)).real/4
            for i,p in enumerate(pauli) for j,q in enumerate(pauli) if i or j]
    assert np.count_nonzero(np.abs(coeffs)>1e-12)==8
    assert math.isclose(sum(x*x for x in coeffs),3/16,rel_tol=1e-12)
    rows=[]
    for tau_us in config["energy_lifetimes_us"]:
        jmat=response(f,c2,d,None if tau_us is None else tau_us*1e-6)
        for t in dev["temperatures_K"]:
            thermal=1+2/np.expm1(dev["Planck_Js"]*f/(dev["Boltzmann_J_per_K"]*t))
            rho=density(jmat,thermal)
            value=float(np.trace(witness@rho).real)
            least=float(np.linalg.eigvalsh(pt(rho))[0])
            if tau_us is None:
                assert abs(eig[0]-value)<1e-8
            gap=-value-2*config["witness_systematic_bound"]
            n=None if gap<=0 else math.ceil((3/8)*math.log(1/config["one_sided_error"])/(gap/2)**2)
            rows.append({"energy_lifetime_us":tau_us,"T_K":t,
                         "min_PT":least,"witness":value,"shots_per_Pauli_setting":n})
    return {"ideal_phase_rad":0.2,"ideal_min_PT":float(eig[0]),
            "witness_operator_diameter":float(np.ptp(np.linalg.eigvalsh(witness))),"rows":rows}


def verify(x,y):
    if isinstance(y,dict):
        assert x.keys()==y.keys()
        for k in y: verify(x[k],y[k])
    elif isinstance(y,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): verify(a,b)
    elif y is None: assert x is None
    else: assert math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-10),(x,y)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    if args.check:
        verify(out,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3915 finite pulses, thermal loss and two-qubit witness checked")
    else:
        print(json.dumps(out,indent=2))
