"""Dense position-space audit of the physical voltage pulse and its operator algebra."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def kron_all(parts):
    out = np.ones((1, 1))
    for part in parts:
        out = np.kron(out, part)
    return out


def run():
    side, mass, width, q = 4, .25, .20, math.pi/2
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    assert (cfg["periods_per_direction"],cfg["dimensionless_mass"],cfg["pulse_time"],
            cfg["isotropic_hopping"],cfg["tag_span"]) == (side,mass,width,1,.02)
    id2 = np.eye(2)
    x = np.array([[0, 1],[1, 0]])
    y = np.array([[0, -1j],[1j, 0]])
    z = np.diag([1., -1.])
    def string(i, last):
        return kron_all([z]*i + [last] + [id2]*(2-i))
    alpha = [string(i, x) for i in range(3)]
    eta = [string(i, y) for i in range(3)]
    signs = [kron_all([z if j == i else id2 for j in range(3)]) for i in range(3)]
    beta = kron_all([z]*3)
    eye = np.eye(8)
    P0 = (eye + 1j * eta[1] @ eta[2])/2
    values, states = np.linalg.eigh(P0 @ (eye+beta)/2)
    inp = states[:, values>.9]
    assert inp.shape == (8, 2)
    positions = list(itertools.product(range(side),repeat=3))
    cells = len(positions)
    H = np.zeros((8*cells,8*cells),complex)
    V = np.zeros(8*cells)
    hoppings = [(-eta[i] - 1j*alpha[i])/2 for i in range(3)]
    for a, site in enumerate(positions):
        x0,y0,z0=site
        aa=slice(8*a,8*a+8)
        H[aa,aa]=mass*beta+sum(eta)
        V[aa]=(-q*(y0-1.5)+.02*((x0+4*z0)/15-.5))/width
        for i, hop in enumerate(hoppings):
            nb=list(site)
            nb[i]=(nb[i]+1)%side
            b=positions.index(tuple(nb))
            bb=slice(8*b,8*b+8)
            H[aa,bb]=hop
            H[bb,aa]=hop.conj().T
    assert np.unique(V).size==cells
    for i,b in enumerate(hoppings):
        left=b@b.conj().T
        right=b.conj().T@b
        assert np.allclose(left+right,eye)
        assert np.allclose(left-right,signs[i]) or np.allclose(left-right,-signs[i])
    adjacency=abs(H)>1e-14
    seen={0}
    while True:
        expanded=seen | set(np.flatnonzero(adjacency[list(seen)].any(axis=0)))
        if len(expanded)==len(seen):
            break
        seen=expanded
    assert len(seen)==8*cells
    init=np.tile(inp,(cells,1))/math.sqrt(cells)
    energies, vectors=np.linalg.eigh(H+np.diag(V))
    final=vectors @ (np.exp(-1j*energies*width)[:,None]*(vectors.conj().T@init))
    momenta=2*np.pi*np.fft.fftfreq(side)
    ks=np.array(list(itertools.product(momenta,repeat=3)))
    transform=np.exp(-1j*ks @ np.asarray(positions).T)/math.sqrt(cells)
    by_k=np.einsum("kx,xab->kab",transform,final.reshape(cells,8,2))
    leak_twist=np.zeros(2)
    leak_smooth=np.zeros(2)
    for k, amplitudes in zip(ks,by_k):
        h=mass*beta+sum(np.sin(v)*a+(1-np.cos(v))*e for v,a,e in zip(k,alpha,eta))
        energy=math.sqrt(mass**2+sum(4*np.sin(k/2)**2))
        phases=np.exp(-.25j*sum(v*np.diag(s) for v,s in zip(k,signs)))
        twist=phases[:,None]*P0*phases.conj()[None,:]
        rotation=(energy*eye+h@beta)/math.sqrt(2*energy*(energy+mass))
        smooth=rotation@P0@rotation.conj().T
        for p,accum in [(twist,leak_twist),(smooth,leak_smooth)]:
            assert np.linalg.norm(p@h-h@p)<1e-13 and np.linalg.norm(p@p-p)<1e-13
            accum+=np.sum(abs((eye-p)@amplitudes)**2,axis=0)
    work=float((np.trace(final.conj().T@H@final).real-
                np.trace(init.conj().T@H@init).real)/2)
    return {"cell_count":cells,"vertices_of_connected_orbital_graph":len(seen),
            "distinct_electrode_values":np.unique(V).size,"minimum_adjacent_sorted_voltage_gap":float(np.min(np.diff(np.unique(V)))),
            "average_twisted_code_leak":float(leak_twist.mean()),
            "average_periodic_smooth_code_leak":float(leak_smooth.mean()),
            "extra_particle_net_voltage_work_in_hopping_units":work}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output=run()
    if parser.parse_args().check:
        saved=json.loads((HERE/"independent_results.json").read_text(encoding="utf-8"))
        assert saved.keys()==output.keys()
        assert all(math.isclose(v,saved[k],abs_tol=2e-13,rel_tol=4e-12) for k,v in output.items())
        print("3679 real-space and two free invariant codes verified")
    else:
        print(json.dumps(output,indent=2,allow_nan=False))
