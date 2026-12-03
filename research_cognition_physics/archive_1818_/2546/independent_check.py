"""Finite singlet-exchange ladder with a single explicitly guarded work store."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def entropy(probabilities):
    p=np.asarray(probabilities, dtype=float)
    return -np.dot(p[p>0],np.log(p[p>0]))


def binary_rel(q,r):
    return q*np.log(q/r)+(1-q)*np.log((1-q)/(1-r))


def ladder(q,steps,width):
    a=np.log((1-q)/(3*q))
    ticks=np.arange(steps-1,-1,-1)
    energies=a*ticks/steps
    pops=1/(1+3*np.exp(energies))
    prev=np.r_[q,pops[:-1]]
    gain=float(energies@(pops-prev))
    losses=sum(binary_rel(l,r) for l,r in zip(prev,pops))
    assert np.isclose(gain+losses,binary_rel(q,0.25))
    assert 0<=losses<=a*(.25-q)/steps+1e-12
    jumps=np.array([1.])
    for pop in pops[:-1]:
        jumps=np.convolve(jumps,[1-pop,pop])
    guard=steps-1
    shifts=np.zeros(2*guard+1)
    shifts[:len(jumps)]+=q*jumps
    shifts[guard:guard+len(jumps)]+=(1-q)*jumps
    assert np.isclose(np.arange(-guard,guard+1)@shifts*a/steps,gain)
    weights=np.convolve(np.ones(width)/width,shifts)
    entropy_cost=entropy(weights)-np.log(width)
    assert -1e-12<=entropy_cost<=np.log1p(2*guard/width)+1e-12
    return {"steps":steps,"width":width,"max_partial_shift":guard,
            "mean_energy_gain_over_kT":round(gain,10),"store_entropy_gain_nats":round(entropy_cost,10),
            "store_free_energy_gain_over_kT":round(gain-entropy_cost,10),
            "irreversible_thermal_stage_gap":round(losses,10)}


def calculate():
    q=1/36
    return {"q":q,"two_particle_available_over_kT":round(binary_rel(q,.25),10),
            "checks":[ladder(q,k,w) for k,w in ((2,16),(8,64),(32,1024),(128,16384))]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if p.parse_args().check:
        assert file.read_bytes()==data
        print("2546 independent",hashlib.sha256(data).hexdigest()[:12])
    else:
        file.write_bytes(data)
