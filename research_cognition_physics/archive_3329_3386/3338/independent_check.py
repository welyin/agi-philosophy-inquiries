"""Quantized compact bridge, Slater-band quantum metric and derivative expansion."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss


HERE = Path(__file__).resolve().parent
GEN = (np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1.]))
ONE = np.eye(2,dtype=complex)
ZERO = np.zeros_like(ONE)
INERTIA = 1.e12


def hamiltonian(edges):
    h = np.zeros((8,8),complex)
    for i,edge in enumerate(edges):
        a = slice(2*i,2*i+2)
        j = (i+1) % 4
        b = slice(2*j,2*j+2)
        h[b,a] = -edge
        h[a,b] = -edge.conj().T
    return h


def face_geometry(b):
    u = np.diag(np.exp(.5j*b*np.array([1.,-1.])))
    v = ONE
    eig, state = np.linalg.eigh(hamiltonian([u,v,u.conj().T,v]))
    gap = eig[2:,None]-eig[:2]
    metrics, masses = [], []
    for target in (0,1):
        for gen in GEN:
            du = 1j*gen@u if target==0 else ZERO
            dv = 1j*gen@v if target==1 else ZERO
            h1 = hamiltonian([du,dv,du.conj().T,dv.conj().T])
            strength = abs(state[:,2:].conj().T@h1@state[:,:2])**2
            metrics.append(float(np.sum(strength/gap**2)))
            masses.append(float(np.sum(2*strength/gap**3)))
    s = math.sin(b/2)**2
    assert math.isclose(sum(metrics),3-3*s/4,abs_tol=1e-13)
    assert math.isclose(masses[3],.5-7*s/16,abs_tol=1e-13)
    return sum(metrics), masses[3]


def quantum_well(b, inertia, size):
    # A localized real-ray oscillator, with the full finite-y ring energy.
    omega=abs(math.sin(b/2))/math.sqrt(2*inertia)
    width=1/math.sqrt(2*inertia*omega)
    x, w = hermgauss(96)
    herm=np.zeros((len(x),size))
    herm[:,0]=1
    herm[:,1]=math.sqrt(2)*x
    for j in range(1,size-1):
        herm[:,j+1]=(math.sqrt(2)*x*herm[:,j]-math.sqrt(j)*herm[:,j-1])/math.sqrt(j+1)
    angle=np.arcsin(math.sin(b/2)*np.sin(width*x))
    energy_over_gap=8*np.sin(angle/4)**2/omega
    mat=herm.T@((w*energy_over_gap/math.sqrt(math.pi))[:,None]*herm)
    mat+=np.diag(np.arange(size)/2+.25)
    off=-np.sqrt(np.arange(1,size-1)*np.arange(2,size))/4
    mat+=np.diag(off,2)+np.diag(off,-2)
    return float(np.linalg.eigvalsh(mat)[0])


def evaluate(d,b):
    metric, bridge_mass = face_geometry(b)
    flat_metric, flat_mass = face_geometry(0.)
    active_faces=d-1
    flat_faces=(d-1)*(d-2)//2
    metric_total=active_faces*metric+flat_faces*flat_metric
    bh_fast=metric_total/(4*INERTIA)
    extra_mass=bridge_mass+(d-2)*flat_mass
    omega=math.sin(b/2)/math.sqrt(2*INERTIA)
    stiffness=math.sin(b/2)**2
    slow_metric=(d-1)/4*(.5/math.tan(b/2))**2
    force=-(d-1)*math.cos(b/2)/(2*math.sqrt(2*INERTIA))
    plus,minus=face_geometry(b+1.e-4)[0],face_geometry(b-1.e-4)[0]
    geometric_force=-active_faces*(plus-minus)/(2.e-4*4*INERTIA)
    return {"directions":d,"relative_angle":b,"bridge_frequency":omega,
            "all_complex_transverse_zero_point":(d-1)*omega,"inward_generalized_force":force,
            "single_bridge_extra_mass":extra_mass,"frequency_with_dynamic_mass_only":
                math.sqrt(stiffness/(2*INERTIA+extra_mass)),
            "filled_band_geometric_scalar":bh_fast,"filled_band_geometric_force":geometric_force,
            "vacuum_width_derivative_slow_scalar":slow_metric/INERTIA,
            "single_real_rms_width_over_separation":1/math.sqrt(4*INERTIA*omega)/b,
            "hierarchy_parameter":1/(math.sqrt(INERTIA)*b**3)}


def calculate():
    rows=[evaluate(d,b) for d in (3,9) for b in (.2,.4,.6)]
    local=[]
    for inertia in (1.e8,1.e10,INERTIA):
        for b in (.2,.6):
            small=quantum_well(b,inertia,12)
            large=quantum_well(b,inertia,20)
            assert abs(small-large)<1.e-11
            local.append({"inertia":inertia,"relative_angle":b,"single_real_ground_over_omega":large})
    return {"t":1.,"a":1.,"common_inertia":INERTIA,"rows":rows,"localized_rayleigh_ritz":local}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=3.e-8,abs_tol=1.e-22)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    values=calculate()
    if p.parse_args().check:
        assert equal(values,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3338 filled-band metric, induced inertia and quantized transverse bridge verified")
