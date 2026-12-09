"""An energy-weighted flux signal and its separate mechanical readout."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def transitions(states, shifts):
    index = {tuple(config):i for i,config in enumerate(states)}
    result = np.zeros((len(states),len(states)))
    for i, config in enumerate(states):
        target = index.get(tuple(config+shifts))
        if target is not None:
            result[target,i] = 1
    return (result+result.T)/2


def check_chain(nsites, extra):
    origin = json.loads((HERE.parent/"3014"/"inputs.json").read_bytes())
    e, b, s = origin["electric_coefficient"],origin["magnetic_coefficient"],origin["scale"]
    states = np.array(list(itertools.product((-1,0,1), repeat=nsites)))
    eye = np.eye(len(states))
    shifts = np.eye(nsites,dtype=int)
    cosine = [transitions(states,z) for z in shifts]
    twin = [transitions(states,shifts[i]-shifts[(i+1)%nsites]) for i in range(nsites)]
    electric = (2*(states*states).sum(axis=1) + ((states-np.roll(states,1,axis=1))**2).sum(axis=1))*e/4
    h = np.diag(electric) + b*sum(eye-m for m in cosine) + extra*sum(eye-m for m in twin)
    eps, vec = np.linalg.eigh(h)
    ground = vec[:,0]
    single = np.array([ground @ m @ ground for m in cosine])
    pairs = np.array([ground @ m @ ground for m in twin])
    out = {}
    for label,v in (("uniform",np.ones(nsites)),("alternating",(-1.)**np.arange(nsites))):
        v /= np.linalg.norm(v)
        observable = states @ v
        kicked = observable*ground
        probs = abs(vec.T @ kicked)**2
        m0 = float(ground @ (observable**2*ground))
        m1 = float((eps-eps[0]) @ probs)
        predicted = (b * (v**2 @ single) + extra*((v-np.roll(v,-1))**2 @ pairs))/2
        np.testing.assert_allclose(m1,predicted,rtol=1e-12)
        assert probs[0] < 1e-20
        center = m1/m0
        # In the registered material "bright" uses only spectral groups with nonzero squared weight;
        # eigenvectors inside degenerate groups need not be reproducible across LAPACK versions.
        grouped = []
        for val,weight in zip(eps,probs):
            if grouped and abs(val-grouped[-1][0]) < 1e-10:
                grouped[-1][1] += weight
            else:
                grouped.append([float(val),float(weight)])
        first = next((val,weight) for val,weight in grouped if weight>1e-10*m0)
        first_gap = first[0]-eps[0]
        assert first_gap<=center+1e-12
        post = kicked / np.sqrt(m0)
        net_force = float((post@h@post-eps[0])/s**2)
        np.testing.assert_allclose(net_force,predicted/(m0*s**2))
        out[label]={"m0":m0,"m1":m1,"spectral_centroid":center,
                    "lowest_visible_numerical_gap":float(first_gap),"lowest_group_weight":first[1]/m0,
                    "heralding_probability":float(m0/max(abs(observable))**2),"conditional_force":net_force}
    return out


def compute():
    model, competitor = check_chain(4,0),check_chain(4,.18)
    a, b = model["uniform"], model["alternating"]
    np.testing.assert_allclose(a["m1"],b["m1"],atol=1e-12)
    ratio = b["m0"]/a["m0"]
    np.testing.assert_allclose(a["conditional_force"]/b["conditional_force"],ratio)
    contrast = competitor["alternating"]["m1"]-competitor["uniform"]["m1"]
    assert contrast > .025
    return {"uniform_model":model,"paired_neighbor_candidate":competitor,
            "force_ratio_from_static_measurements":ratio,"competitor_first_moment_contrast":contrast}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    else:
        np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    out=compute()
    f=HERE/"independent_results.json"
    if args.write:
        with f.open("x",encoding="utf8") as dest:
            dest.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    else:
        compare(out,json.loads(f.read_bytes()))
        print("3015 independent: full frequency moments, conditional mechanical force and correlated shift verified")
