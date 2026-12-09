"""Electromagnetic response of coexisting charges sharing the same mass register."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C2 = 1.4


def source_module(label,n):
    spec=importlib.util.spec_from_file_location(label,HERE.parent/str(n)/"check.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mirror_factors(omega,gap):
    # V^dagger V = 2 t^2 W; here t=1, independent of mass and gap.
    return 2*gap/(gap**2+omega**2), 2/(gap**2+omega**2)


def bare_spectrum(k,m,d):
    eye=np.eye(2)
    st=np.linalg.norm(np.sin(k))
    v=np.sqrt(2*np.sum(1-np.cos(k)))
    h=np.block([[np.array([[m,st],[st,-m]]),v*eye],
                [v*eye,np.diag([-d,d])]])
    return np.linalg.eigvalsh(h)


def loaded_torus_energy(m,gap,shape,amplitude):
    # At each transverse momentum compress only the static arm map by its polar decomposition.
    nx,ny,nz=shape
    eye=np.eye(nx)
    shift=np.roll(eye,-1,axis=0)
    px=(shift-shift.T)/(2j)
    cx=(shift+shift.T)/2
    X=np.array([[0,1],[1,0]])
    Y=np.array([[0,-1j],[1j,0]])
    Z=np.diag([1,-1])
    id2=np.eye(2)
    phase=amplitude*np.cos(2*np.pi*np.arange(nx)/nx)
    total=0.
    for ky in 2*np.pi*np.arange(ny)/ny:
        py=np.diag(np.sin(ky+phase))
        cy=np.diag(np.cos(ky+phase))
        for kz in 2*np.pi*np.arange(nz)/nz:
            odd=np.kron(px,X)+np.kron(py,Y)+np.kron(np.sin(kz)*eye,Z)
            W=np.kron((3-np.cos(kz))*eye-cx-cy,id2)+np.kron(px@py-py@px,1j*Z)/2
            values,vectors=np.linalg.eigh(W)
            assert min(values)>-1e-10
            arm=(vectors*np.sqrt(2*np.maximum(values,0)))@vectors.conj().T
            I=np.eye(2*nx)
            h=np.block([[m*I,odd],[odd,-m*I]])
            arms=np.kron(id2,arm)
            full=np.block([[h,arms],[arms,-gap*np.kron(Z,I)]])
            total+=sum(np.linalg.eigvalsh(full)[:4*nx])
    # The flat negative spectators add the same constant to all three readings.
    return total/(nx*ny*nz)


def run():
    em=source_module("static_charged_ports",3502)
    electric=source_module("optical_charged_ports",3497)
    em.relay=mirror_factors
    electric.P["routing"]={"orthogonal":0,"coherent":1}
    rows=[]
    for m in [.25,.5,.8]:
        gap=4*m
        w=np.full(3,2/gap)
        pair=[]
        for n,order in ((64,40),(96,64)):
            # The current, including the flat high orbitals, follows the real original arms.
            e=electric.bulk(n,m,gap,np.ones(3),w,np.ones(3),[1])["y:1"]["electric"]
            b=float(sum(em.soft(m,gap,n,order)))
            pair.append(np.array([e,b]))
        e,b=pair[-1]
        h=.001
        k=np.array([h,0,0])
        # The rest active particle is the lower of two positive bright levels near zero momentum.
        v2=(bare_spectrum(k,m,gap)[2]**2-m*m)/h**2
        assert abs(v2-C2)<2e-5
        # Independent finite-q, finite-torus check of the rescaled magnetic vertices.
        shape=[8,6,6]
        kernel=sum(em.box(m,gap,shape,48))
        e0=loaded_torus_energy(m,gap,shape,0.)
        estimates=[4*(loaded_torus_energy(m,gap,shape,a)-e0)/(a*2*np.sin(np.pi/shape[0]))**2
                   for a in (.02,.01)]
        direct=(4*estimates[1]-estimates[0])/3
        assert abs(direct-kernel)<2e-6,(m,direct,kernel)
        rows.append({"m":m,"auxiliary_gap":gap,"electric":e,"magnetic":b,"deficit":b-C2*e,
                     "magnetic_finite_torus":float(kernel),"refilled_finite_torus":float(direct),"convergence_abs":np.abs(pair[1]-pair[0]).tolist(),
                     "curvature_at_k001":float(v2)})
    def totals(selected):
        e=sum(rows[i]["electric"] for i in selected)
        b=sum(rows[i]["magnetic"] for i in selected)
        return [float(e),float(b),float(b/e)]
    two=totals([0,2])
    three=totals([0,1,2])
    offset=C2*two[0]-two[1]
    # Choose the positive one-term realization of the measured two-sample offset.
    e_b=max(0.,-offset/C2)
    b_b=max(0.,offset)
    added=(three[1]+b_b)/(three[0]+e_b)
    return {"rows":rows,"coexisting_light_heavy_e_M_ratio":two,"coexisting_three_e_M_ratio":three,
            "two_species_reference_empty_e_M":[float(e_b),float(b_b)],
            "after_adding_middle_ratio":float(added),
            "third_residual_with_any_two_species_calibrated_source":rows[1]["deficit"]}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=1e-8,rtol=2e-7))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    current=run()
    path=HERE/"independent_results.json"
    if check:
        assert close(current,json.loads(path.read_text(encoding="utf8")))
        print("3503 coexisting charged bands and photon response checked")
    else:
        path.write_text(json.dumps(current,indent=2)+"\n",encoding="utf8")
