"""Finite-time mechanical signal in a nine-site-per-axis hinge array."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")
SIZE = 9
SHAPE = (SIZE,) * 3
L0 = math.sqrt(8 / 3)
G = .1
K_LINK = .4
TIMES = (.25, 1., 2., 4., 6.)
PORTS = ((0,0,0), (1,0,0), (1,1,0), (2,0,0), (3,0,0), (5,0,0))


def drive(mode):
    weight = np.zeros(SHAPE)
    weight[0,0,0] = 1.
    if mode == "two_movable_ends":
        weight[2,0,0] = -1.
    projected = weight-weight.mean() if mode == "ideal_mean_clamp" else weight
    return weight, projected


def simulation(mode, step):
    weight, push = drive(mode)
    u = np.zeros(SHAPE)
    velocity = np.zeros(SHAPE)
    samples = []
    max_gap_error = 0.

    def acceleration(q):
        force = -(1+6*K_LINK)*q
        for axis in range(3):
            force += K_LINK*(np.roll(q,1,axis) + np.roll(q,-1,axis))
        return force + push * (G/(L0+np.sum(weight*q))**2)

    def sample(time):
        edge_energy = .5*K_LINK*sum(np.sum((u-np.roll(u,1,axis))**2) for axis in range(3))
        spring = .5*np.sum(u*u)
        kinetic = .5*np.sum(velocity*velocity)
        photon = G/(L0+np.sum(weight*u))
        balance = photon+kinetic+spring+edge_energy-G/L0
        assert np.min(L0+u)>0 and np.max(L0+u)<math.sqrt(3)
        return {"s": time, "hinge_extensions": [float(u[xyz]) for xyz in PORTS],
                "mean_extension": float(u.mean()), "max_abs_x1_plane": float(np.max(abs(u[1]))),
                "photon": float(photon), "kinetic": float(kinetic), "local_spring": float(spring),
                "bond_spring": float(edge_energy), "energy_residual": float(balance)}

    for j in range(1, round(TIMES[-1]/step)+1):
        k1 = acceleration(u)
        v2 = velocity + .5*step*k1
        k2 = acceleration(u + .5*step*velocity)
        v3 = velocity + .5*step*k2
        k3 = acceleration(u + .5*step*v2)
        v4 = velocity + step*k3
        k4 = acceleration(u + step*v3)
        u += (step/6)*(velocity + 2*v2 + 2*v3 + v4)
        velocity += (step/6)*(k1 + 2*k2 + 2*k3 + k4)
        if j in {round(t/step) for t in TIMES}:
            data = sample(j*step)
            max_gap_error = max(max_gap_error,abs(data["energy_residual"]))
            samples.append(data)
    assert max_gap_error < 1e-11
    if mode != "single_anchored_end":
        assert all(abs(x["mean_extension"]) < 1e-15 for x in samples)
    if mode == "two_movable_ends":
        assert all(x["max_abs_x1_plane"] < 1e-15 for x in samples)
    return samples


def compute():
    modes = {}
    for mode in ("single_anchored_end","ideal_mean_clamp","two_movable_ends"):
        coarse = simulation(mode, .0125)
        fine = simulation(mode, .00625)
        difference = max(abs(x-y) for c,f in zip(coarse,fine)
                         for x,y in zip(c["hinge_extensions"], f["hinge_extensions"]))
        assert difference < 3e-10
        modes[mode] = {"samples": fine, "coarse_fine_max_displacement_change": difference}
    f0 = G/L0**2
    momenta = np.arange(SIZE)*2*np.pi/SIZE
    sx,sy,sz = np.meshgrid(*([np.sin(momenta/2)**2]*3),indexing="ij")
    mode_frequencies = np.sqrt(1+4*K_LINK*(sx+sy+sz))
    vacuum_sigma = math.sqrt(np.mean(1/mode_frequencies)/(2e4))
    contrast = modes["ideal_mean_clamp"]["samples"][2]["hinge_extensions"][1]
    return {"size":list(SHAPE), "inertia":1e8, "coordinate_time_per_s":1e4,
            "onsite_stiffness":1, "bond_stiffness":K_LINK,"quantum_coefficient":G,
            "number_in_cavity":1, "ports":[list(p) for p in PORTS],
            "unloaded_unclamped_harmonic_site_rms_hbar1":vacuum_sigma,
            "per_arm_shots_for_five_standard_errors_if_run_sd_le_0p0071":
                math.ceil(2*(5*.0071/contrast)**2),
            "free_first_nonzero_coefficient_at_x_1_and_3":
                [f0*K_LINK**d/math.factorial(2*d+2) for d in (1,3)],
            "clamped_remote_s_squared_coefficient":-f0/(2*SIZE**3), "modes":modes}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    else:
        assert math.isclose(x,y,rel_tol=2e-9,abs_tol=1e-13)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    data = compute()
    if args.check:
        compare(data,json.loads(OUT.read_text(encoding="utf-8")))
        print("3432 independent --check passed")
    else:
        OUT.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
