"""Common acceleration, internal heating, and sharp uncertainty across material samples."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def internal_kinetic(p,m):
    return np.sum(p**2/(2*m))-p.sum()**2/(2*m.sum())


def resistance(masses,edges,budget):
    size=len(masses)
    lap=np.zeros((size,size))
    for i,j in edges:
        diff=np.eye(size)[i]-np.eye(size)[j]
        reduced=1/(1/masses[i]+1/masses[j])
        lap+=reduced*np.outer(diff,diff)
    assert np.linalg.matrix_rank(lap)==size-1
    target=np.eye(size)[0]-np.eye(size)[-1]
    witness=np.linalg.pinv(lap,hermitian=True)@target
    r=target@witness
    witness*=math.sqrt(budget/r)
    assert math.isclose(witness@lap@witness,budget,rel_tol=1e-12)
    assert math.isclose(abs(target@witness),math.sqrt(r*budget),rel_tol=1e-12)
    return {"endpoint_resistance":float(r),"worst_ratio_difference":float(abs(target@witness))}


def run(cfg):
    row=cfg["hidden"]
    m=np.array(row["masses"],float)
    eta=np.array(row["ratios"])
    p=np.array(row["momenta"],float)
    kick=row["impulse"]
    q=m*eta
    e0=internal_kinetic(p,m)
    plus=internal_kinetic(p+q*kick,m)-e0
    minus=internal_kinetic(p-q*kick,m)-e0
    variance=np.sum(m*(eta-np.average(eta,weights=m))**2)
    assert math.isclose((plus+minus)/2,kick*kick*variance/2)
    bound=math.sqrt(variance*(1/m[0]+1/m[-1]))
    assert math.isclose(abs(eta[0]-eta[-1]),bound)
    overlap=cfg["overlap"]
    edges=overlap["pair_edges"]
    mass=np.array(overlap["masses"],float)
    b=overlap["total_variance_upper"]
    rate=cfg["frequency"]["angular_frequency"]
    times=np.array(cfg["frequency"]["rectangular_durations_over_period"])*2*math.pi/rate
    window=np.sinc(rate*times/(2*math.pi))**2
    return {"initial_momenta_internal_work_plus_minus":[float(plus),float(minus)],
            "even_internal_work":float((plus+minus)/2),
            "common_boost_even_work":float((q.sum()*kick)**2/(2*m.sum())),
            "source_recoil_even_work":float((q.sum()*kick)**2/(2*row["source_mass"])),
            "sharp_single_pair_bound":bound, "chain":resistance(mass,edges,b),
            "chain_with_extra_test":resistance(mass,edges+[overlap["extra"]],b),
            "finite_rectangular_pulse_heating_fraction":[round(float(x),12) for x in window]}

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
