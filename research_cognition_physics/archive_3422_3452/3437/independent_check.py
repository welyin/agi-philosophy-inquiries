"""Local charge-writing spectra of a two-dot polarizer, using momentum-space sine quadrature."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spectrum(charge, dipole, tunnel, p, kinetic):
    levels = []
    for z in (1,-1):
        diag = (charge-dipole*z)**2/4 + (p-dipole*z/2)**2
        levels.append(kinetic + np.diag(diag))
    flip = -tunnel*np.eye(len(p))
    return np.linalg.eigh(np.block([[levels[0],flip],[flip,levels[1]]]))


def shift(psi, steps):
    out = np.zeros_like(psi)
    if steps > 0:
        out[:, steps:] = psi[:, :-steps]
    else:
        out[:, :steps] = psi[:, -steps:]
    return out.ravel()


def solve(radius, per_unit, dipole, tunnel):
    n = 2*radius*per_unit-1
    indices = np.arange(1,n+1)
    p = indices/per_unit-radius
    sine = math.sqrt(2/(n+1))*np.sin(np.pi*np.outer(indices,indices)/(n+1))
    wave = np.pi*indices/(2*radius)
    kinetic = (sine*(wave**2/4)) @ sine.T
    e0, basis = spectrum(0,dipole,tunnel,p,kinetic)
    e1, final = spectrum(1,dipole,tunnel,p,kinetic)
    freq = e1-e0[0]
    psi = basis[:,0].reshape(2,n)
    occ = psi**2
    pz = np.sum(occ*p*np.array([1,-1])[:,None])
    shifts = [shift(psi,direction*per_unit//2) for direction in (1,-1)]
    amplitudes = [final.T @ state for state in shifts]
    sites = []
    for site, amp in enumerate(amplitudes):
        probabilities = amp**2
        voltage = (p-dipole*np.array([1,-1])[:,None]) if site == 0 else -p
        mean = float(probabilities @ freq)
        variance = float(probabilities @ (freq-mean)**2)
        assert abs(sum(probabilities)-1) < 5.e-12
        assert abs(mean-.5) < 5.e-10
        assert abs(variance-np.sum(occ*voltage**2)) < 6.e-10
        sites.append({"first_six_weights":probabilities[:6].tolist(),"weight_above_six":float(sum(probabilities[6:])),
                      "mean_work":mean,"work_variance":variance})
    cross = amplitudes[0]*amplitudes[1]
    interferometer = []
    for relative_sign in (1,-1):
        weights = (amplitudes[0]+relative_sign*amplitudes[1])**2
        interferometer.append({"relative_sign":relative_sign,"first_six_strengths":weights[:6].tolist(),
                               "total_strength":float(sum(weights)),
                               "conditional_ground_probability":float(weights[0]/sum(weights))})
    assert abs(sites[0]["work_variance"]-sites[1]["work_variance"] - (dipole**2-2*dipole*pz)) < 1.e-9
    assert abs(sum(cross)-np.dot(shifts[0],shifts[1])) < 1.e-12
    return {"p_cutoff":radius,"samples_per_unit":per_unit,"hilbert_dimension":2*n,
            "ground_pZ":float(pz),"first_six_transfer_energies":freq[:6].tolist(),"sites":sites,
            "source_path_cross_first_six":cross[:6].tolist(),"coherent_two_ports":interferometer}


def calculate():
    grids = [(6,12),(7,20)]
    return {"parameters":{"node_capacitances":[1,1],"inductance":2,"unit_charge":1,"hbar":1,
                          "dipole":.35,"tunnel":.5,"initial_charge":0,"final_charge":1},
            "grids":[solve(r,n,.35,.5) for r,n in grids]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5.e-8,abs_tol=8.e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = calculate()
    target = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(target.read_text(encoding="utf8")))
        print("3437 local charge addition spectra, work moments and two-route interference verified")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
