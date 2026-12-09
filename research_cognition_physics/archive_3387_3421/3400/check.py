"""Finite neutral source and separated field receiver, using exactly three independent link angles."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def sample(kappa, copies, steps, mesh, damping, third_bridge=True):
    # Bottom 0,1,2. Top 3,4,5,6. Internal column vertices start at 7.
    nsites = 7
    edges = [(0,1), (1,2), (3,4), (4,5), (5,6), (6,3)]
    for j in range(3 if third_bridge else 2):
        last = j
        for _ in range(1,steps):
            edges.append((last, nsites))
            last = nsites
            nsites += 1
        edges.append((last, 3+j))
    # Non-tree edges on a full sample. With one column removed we still average
    # the redundant angle; its integration is a pure gauge volume of one.
    chords = [(3,4), (4,5), (6,3)]
    gauge = {edge: i for i, edge in enumerate(chords)}
    phases = 2*np.pi*(np.arange(mesh)+.5)/mesh
    grid = np.asarray(np.meshgrid(phases,phases,phases,indexing="ij")).reshape(3,-1).T
    normalizer = response = conditional_field_var = 0.
    for start in range(0,len(grid),1024):
        a = grid[start:start+1024]
        k = np.broadcast_to(np.eye(nsites,dtype=complex),(len(a),nsites,nsites)).copy()
        for left,right in edges:
            amp = -kappa*np.exp(1j*a[:,gauge[left,right]]) if (left,right) in gauge else -kappa
            k[:,left,right] = amp
            k[:,right,left] = np.conjugate(amp)
        unweighted = np.linalg.slogdet(k)[1]
        k[:,np.arange(3),np.arange(3)] += damping
        guarded = np.linalg.slogdet(k)[1]
        g = np.linalg.inv(k)
        top = np.sin(a.sum(axis=1))
        triangle = (g[:,0,1]*g[:,1,2]*g[:,2,0]).imag
        scale = np.exp(-copies*unweighted)
        # Numerator is the damped Gaussian integral, denominator the natural unperturbed sample.
        response -= copies*(copies**2-1)*np.sum(np.exp(-copies*guarded)*triangle*top)
        normalizer += scale.sum()
        conditional_field_var += np.sum(scale*top**2)
    return {"mixed_response":float(response/normalizer),
            "top_sine_variance":float(conditional_field_var/normalizer),
            "weak_hopping_leading":-copies*(copies**2-1)*kappa**(4+6*steps)
                / (2*(1+damping)**(3*copies+6)) if third_bridge else 0.}


def evaluate():
    readings = []
    for k, steps, enabled in CFG["settings"]:
        rows = {str(g):sample(k,CFG["copies"],steps,g,CFG["damping"],enabled)
                for g in CFG["meshes"]}
        readings.append({"kappa":k,"length_of_each_column":steps,"third_bridge":enabled,
                         "quadratures":rows})
    return {"readings":readings, "max_absolute_source":
            (math.e*CFG["damping"])**-3}


def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-7,abs_tol=2e-22)


if __name__ == "__main__":
    r=evaluate()
    target=HERE/"results.json"
    if "--check" in sys.argv:
        assert match(r,json.loads(target.read_text(encoding="utf8")))
        print("Three-station source and two-column control verified.")
    else:
        target.write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
