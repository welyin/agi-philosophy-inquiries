"""Finite graph Lie closure and clock time needed for a genuinely complex readout."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def edge(n,i,j,phase):
    a=np.zeros((n,n),complex)
    a[i,j]=cmath.exp(1j*phase)
    a[j,i]=-a[i,j].conjugate()
    return a


def rank_of_lie_closure(generators):
    basis=[]
    def add(a):
        a=a.copy()
        for _ in range(2):
            for b in basis:
                a-=np.vdot(b,a).real*b
        norm=np.linalg.norm(a)
        if norm>1e-10:
            basis.append(a/norm)
    for item in generators:
        add(item)
    # Jacobi suffices to span all nested commutators with original generators.
    i=0
    while i<len(basis):
        b=basis[i]
        for item in generators:
            add(b@item-item@b)
        i+=1
    assert all(np.linalg.norm(b+b.conj().T)<1e-11 and abs(np.trace(b))<1e-11 for b in basis)
    return len(basis)


def run(cfg):
    n=cfg["vertices"]
    tree=[edge(n,*e,0) for e in cfg["tree"]]
    phases=cfg["chord_phase_examples_rad"]
    ranks=[]
    for pair in phases:
        gens=tree+[edge(n,*e,phase) for e,phase in zip(cfg["chords"],pair)]
        ranks.append(rank_of_lie_closure(gens))
    assert ranks==[n*(n-1)//2]*2+[n*n-1]*2
    target=np.zeros(n,complex)
    target[[0,4]]=[1/math.sqrt(2),1j/math.sqrt(2)]
    e = edge(n,0,4,math.pi/2)
    angle=math.pi/4
    pulse=np.eye(n)+math.sin(angle)*e+(1-math.cos(angle))*(e@e)
    fidelity=float(abs(np.vdot(target,pulse[:,0]))**2)
    max_real=float(np.linalg.eigvalsh(np.outer(target,target.conj()).real).max())
    assert math.isclose(fidelity,1) and math.isclose(max_real,.5)
    epsilon=cfg["target_error"]
    small=phases[-1][0]
    bound=(math.pi/4-math.acos(math.sqrt(1-epsilon)))/abs(math.sin(small))
    return {"real_dimensions":ranks,"best_real_fidelity":max_real,
            "quarter_pulse_fidelity_at_imaginary_chord":fidelity,
            "registered_pulse_area_pi_over_four":angle,
            "minimum_integrated_chord_time_at_small_flux_in_hbar_per_J":bound}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
