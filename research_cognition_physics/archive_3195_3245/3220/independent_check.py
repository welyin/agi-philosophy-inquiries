"""Recover the edge kinetic energies by actual finite-time phase operations on selected force ports."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
MODEL = runpy.run_path(str(HERE.parent / "3217/check.py"))
ACTIVE = (3, 21, 24, 42)
EDGES = ((3,21), (3,24), (21,24), (3,42), (24,42))
CYCLES = 128


def evaluate():
    omega = MODEL["OMEGA"]
    duration = CYCLES * 2*math.pi/omega
    mean_force = math.pi/(duration * MODEL["FS"])
    # Smooth closed loop: the envelope and its first derivative vanish at both ends.
    t = 2*math.pi*np.arange(1024)/1024
    envelope = 1-np.cos(2*t)
    assert abs(np.mean(envelope*np.exp(1j*t))) < 1e-14
    assert abs(duration*mean_force*MODEL["FS"]*np.mean(envelope)-math.pi) < 1e-13
    seed, _ = MODEL["prepare"](MODEL["INP"]["background_preparations"]["intact_two_dimers"])
    s, forces, masses, coeff = [], [], [], []
    old = MODEL["OLD"]
    for mask in range(8):
        bits = old["swap"](seed,[pair for j,pair in enumerate(MODEL["CTRL"]) if mask>>j&1])
        for k, site in enumerate(MODEL["RAIL"]):
            _, source, force, energy = MODEL["static"](bits, site)
            s.append(source)
            forces.append(force)
            masses.append(energy)
            coeff.append((-1)**(mask.bit_count()+k))
    s = np.array(s)
    assert np.all(s.sum(axis=1)==s[0].sum())
    f = np.array(forces)
    overlaps = np.exp(-np.sum((f[:,None]-f[None,:])**2,axis=2)/(4*omega))
    psi = np.array(coeff)/math.sqrt(len(coeff))*np.exp(-1j*duration*np.array(masses))
    rho = psi[:,None]*psi[None,:].conj()*overlaps
    v = MODEL["V"]
    baseline_kinetic = np.trace(rho @ v).real
    terms = {e:np.zeros_like(v) for e in EDGES}
    for i,j in zip(*np.nonzero(np.triu(v,1))):
        change = s[i]-s[j]
        endpoints = tuple(np.flatnonzero(change))
        assert set(change[list(endpoints)]) == {-1,1}
        terms[endpoints][i,j] = terms[endpoints][j,i] = v[i,j]

    def contrast(mask):
        phase = (-1.)**s[:,list(mask)].sum(axis=1)
        return phase[:,None]*v*phase[None,:] - v

    def work(mask):
        return np.trace(rho @ contrast(mask)).real

    reconstructed = {}
    for (u,w), bare in terms.items():
        op = (contrast([u,w])-contrast([u])-contrast([w]))/4
        assert np.max(np.abs(op-bare)) < 1e-14
        recon = (work([u,w])-work([u])-work([w]))/4
        assert abs(recon-np.trace(rho@bare).real)<1e-13
        reconstructed[f"{u}_{w}"] = round(recon,9)
    assert np.max(abs(contrast(ACTIVE))) < 1e-14
    assert abs(sum(reconstructed.values())-baseline_kinetic)<5e-9
    return {"dimensionless_full_cycle_time": round(duration,9), "cycles": CYCLES,
            "mean_peak_added_station_force": [round(mean_force,8),round(2*mean_force,8)],
            "finite_oscillator_example": "uniform 24 amplitudes with alternating signs and branch relaxed oscillators; six prior positive-charge moves",
            "no_drive_control_kinetic_energy_Jzz": round(baseline_kinetic,9),
            "individual_edge_energy_Jzz": reconstructed,
            "four_single_station_work_contrasts_Jzz": [round(work([v]),9) for v in ACTIVE],
            "pair_cut_work_contrasts_Jzz": {f"{a}_{b}":round(work([a,b]),9) for a,b in EDGES},
            "uniform_work_contrast_Jzz": round(work(ACTIVE),9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "independent_results.json"
    evidence = evaluate()
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == evidence
    else:
        path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
