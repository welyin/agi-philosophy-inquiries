"""Finite-volume particle/hole shear on a neutral pair of polarizable plates."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
ALPHA = [np.kron(X, a) for a in (X, Y, Z)]
BETA = np.kron(Z, I2)
OCCUPATION = (np.eye(4)+BETA)/2
LENGTH, MASS, SPRING, COUPLING, RANGE = 8, 25, 1, 8, 0.02


def evaluate(m, x, target):
    volume = LENGTH**3
    shift = x*x/(2*(1+(x/RANGE)**2))
    energy = 0.0
    gap = None
    population = 0.0
    for index in itertools.product(range(LENGTH), repeat=3):
        k = 2*np.pi*np.array(index)/LENGTH
        w = m + (1-np.cos(k)).sum()
        h = w*BETA - COUPLING*shift*OCCUPATION
        h = h + sum(np.sin(ki)*a for ki, a in zip(k,ALPHA))
        e, v = np.linalg.eigh(h)
        energy += e[:2].sum()
        population += np.trace(v[:,:2].conj().T@OCCUPATION@v[:,:2]).real
        if index==target:
            gap = e[2]-e[1]
    return (energy/volume+SPRING*x*x/2, float(gap), population/volume)


def get_results():
    rows = []
    for m in (0.25, 0.8):
        for target in ((0,0,0),(2,0,0),(2,2,0)):
            e0, gap0, occ0 = evaluate(m, 0.0, target)
            k = 2*np.pi*np.array(target)/LENGTH
            w = m + np.sum(1-np.cos(k))
            contrast = w/np.hypot(w, np.linalg.norm(np.sin(k)))
            stiffness = SPRING-COUPLING*occ0
            change = -COUPLING*contrast/LENGTH**3
            # Curvature of the independently diagonalized excitation energy.
            steps = (2e-4,1e-4)
            estimates = []
            for step in steps:
                energy, gap, _ = evaluate(m, step, target)
                estimates.append((2*(energy-e0)/step**2,
                                  2*(gap-gap0)/(step**2*LENGTH**3)))
            curvature = (4*np.array(estimates[1])-np.array(estimates[0]))/3
            assert abs(curvature[0]-stiffness)<8e-6 and abs(curvature[1]-change)<4e-8
            assert change<0<stiffness+change
            rows.append({"m":m,"k_index":list(target),"pair_energy":round(gap0,10),
                         "added_upper_population":round(float(contrast),10),
                         "sea_upper_per_cell":round(float(occ0),10),
                         "sea_stiffness":round(float(stiffness),10),
                         "pair_delta_stiffness":round(float(change),10),
                         "sea_frequency":round(float(np.sqrt(stiffness/MASS)),10),
                         "prepared_frequency":round(float(np.sqrt((stiffness+change)/MASS)),10)})
    return {"periodic_length":LENGTH,"spring_and_mass_per_cell":[SPRING,MASS],
            "coupling_and_saturation":[COUPLING,RANGE],"rows":rows}


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    check=args.parse_args().check
    results=get_results()
    path=HERE/"independent_results.json"
    if check:
        assert json.loads(path.read_text(encoding="utf8"))==results
        print("3498 independently diagonalized sea and neutral-pair spring checks passed")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
