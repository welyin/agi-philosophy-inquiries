"""Physical plaquette flux, filled-state energies, and exact two-impulse absorption."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MASSES = {"light": (math.sqrt(5)-1)/2, "heavy": (math.sqrt(5)+1)/2}


def filled_energies(planar_squared, nz):
    energies = {}
    z2 = 4*np.sin(2*np.pi*np.arange(nz)/nz)**2
    for tag, m in MASSES.items():
        energies[tag] = -sum(np.sqrt(m*m+planar_squared+s).mean() for s in z2)/nz
    return energies


def flux_case(q, cells, nz):
    """Actual periodic box q*cells by q*cells by nz; q is divisible by four."""
    L = q*cells
    B = 2*np.pi/q
    momenta = 2*np.pi*np.arange(L)/L
    zerosq = 4*(np.sin(momenta[:,None])**2 + np.sin(momenta[None,:])**2)
    at_zero = filled_energies(zerosq,nz)
    squared = []
    for xphase in range(cells):
        edge = np.exp(2j*np.pi*xphase/cells)
        for yphase in range(cells):
            onsite = 2*np.cos((np.pi+B)*np.arange(q) + 2*np.pi*yphase/L)
            h = np.diag(onsite)+np.diag(np.ones(q-1),1)+np.diag(np.ones(q-1),-1)
            if abs(edge.imag)>1e-14:
                h = h.astype(complex)
                h[-1,0],h[0,-1] = edge, edge.conjugate()
            else:
                h[0,-1] = h[-1,0] = edge.real
            squared.extend(np.linalg.eigvalsh(h)**2)
    at_B = filled_energies(np.array(squared),nz)
    costs = {tag: at_B[tag]-at_zero[tag] for tag in MASSES}
    coeff = {tag: 2*val/B**2 for tag,val in costs.items()}
    return {"q": q, "box": [L,L,nz], "B": B, "energies_B_per_site": at_B,
            "energies_0_per_site": at_zero, "delta_per_site": costs,
            "twice_cost_over_B2": coeff, "total_twice_cost_over_B2": sum(coeff.values())}


def real_space_hamiltonian(B, Ay=0.):
    L=4
    coords = list(itertools.product(range(L),repeat=3))
    index = {r:i for i,r in enumerate(coords)}
    D=np.diag(np.ones(3),1)+np.diag(np.ones(3),-1)
    P=np.diag([(-1)**sum(r) for r in coords])
    h=np.zeros((L**3,L**3),complex)
    for i,r in enumerate(coords):
        for axis in range(3):
            s=list(r)
            s[axis]=(s[axis]+1)%L
            j=index[tuple(s)]
            link=-1j*(-1)**sum(r[:axis])*np.exp(1j*(B*r[0]+Ay if axis==1 else 0.))
            h[i,j]+=link
            h[j,i]+=link.conjugate()
    return np.kron(h,np.eye(4))+np.kron(P,D)


def small_pulse(A, time):
    e0, v0=np.linalg.eigh(real_space_hamiltonian(0.))
    e1, v1=np.linalg.eigh(real_space_hamiltonian(0., A))
    occupied=v0[:,e0<0]
    evolved=v1@(np.exp(-1j*time*e1)[:,None]*(v1.conj().T@occupied))
    occupations=(np.abs(v0.conj().T@evolved)**2).sum(axis=1)
    return {"pairs_per_site": float(occupations[e0>0].sum()/64),
            "work_per_site": float((e0@occupations-e0[e0<0].sum())/64)}


def pulse_and_electric(n, A):
    p=2*np.pi*np.arange(n)/n
    dx,dy,dz=2*np.sin(p[:,None,None]),2*np.sin(p[None,:,None]),2*np.sin(p[None,None,:])
    shifted=2*np.sin(p[None,:,None]+A)
    heavy_new=math.hypot(MASSES["heavy"],2*math.sin(A))
    T=np.pi/heavy_new
    rows={}
    for tag,m in MASSES.items():
        E0=np.sqrt(m*m+dx**2+dy**2+dz**2)
        E1=np.sqrt(m*m+dx**2+shifted**2+dz**2)
        contrast=(m*m+dx**2+dz**2)*(shifted-dy)**2/(E0*E1)**2
        pop=contrast*np.sin(T*E1)**2
        velocity_interband_sq=4*np.cos(p[None,:,None])**2*(1-(dy/E0)**2)
        rows[tag]={"rest_pair_probability":float(pop[0,0,0]),"pairs_per_spatial_site":float(pop.mean()),
                   "work_per_spatial_site":float((2*E0*pop).mean()),
                   "electric_coefficient_from_occupations":float((velocity_interband_sq/(4*E0**3)).mean())}
    return {"uniform_A":A,"duration":T,"box_n":n,"sectors":rows}


def compute():
    small=flux_case(4,1,4)
    direct=[float(np.linalg.eigvalsh(real_space_hamiltonian(B))[:128].sum()/64) for B in (0., np.pi/2)]
    assert np.max(np.abs(np.array(direct)-[sum(small[k].values()) for k in ("energies_0_per_site","energies_B_per_site")])) < 1e-12
    configs=[(16,2),(32,2),(64,1),(64,2),(128,1),(256,1),(512,1)]
    vals=[flux_case(q,n,64) for q,n in configs]
    assert abs(vals[2]["total_twice_cost_over_B2"]-vals[3]["total_twice_cost_over_B2"])<2e-6
    extrap={}
    for tag in MASSES:
        coarse=vals[-2]["twice_cost_over_B2"][tag]
        fine=vals[-1]["twice_cost_over_B2"][tag]
        extrap[tag]=(4*fine-coarse)/3
    p1,p2 = pulse_and_electric(48,np.pi/6),pulse_and_electric(96,np.pi/6)
    direct_pulse=small_pulse(p2["uniform_A"],p2["duration"])
    small_p=pulse_and_electric(4,np.pi/6)
    for key, other in (("pairs_per_site","pairs_per_spatial_site"),("work_per_site","work_per_spatial_site")):
        assert abs(direct_pulse[key]-sum(r[other] for r in small_p["sectors"].values()))<1e-12
    assert p2["sectors"]["heavy"]["rest_pair_probability"] < 1e-27
    assert .5<p2["sectors"]["light"]["rest_pair_probability"]<.8
    Eu=sum(row["electric_coefficient_from_occupations"] for row in p2["sectors"].values())
    return {"small_direct_full_H_ground_energies_0_and_pi_over_2":direct,"small_reduced":small,
            "physical_flux_samples":vals,"B2_Richardson_from_q256_q512":extrap,
            "inferred_magnetic_over_electric":sum(extrap.values())/Eu,
            "electric_pulse_fine":p2,"electric_pulse_coarse":p1,
            "small_direct_full_H_electric_pulse":direct_pulse}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=5e-8,abs_tol=2e-10), (a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    data=compute()
    file=HERE/"independent_results.json"
    if opt.check:
        compare(data,json.loads(file.read_text(encoding="utf-8")))
        print("3411 independent --check passed")
    else:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
