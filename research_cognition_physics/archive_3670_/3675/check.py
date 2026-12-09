"""Axis leakage of a rank-four encoding and the charge-bank/sea control."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def generators():
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])

    def product(seq):
        return np.kron(np.kron(seq[0], seq[1]), seq[2])

    def fermions(local):
        return [product([z]*i + [local] + [eye]*(2-i)) for i in range(3)]
    return fermions(x), fermions(y), product([z]*3)


def leak_scale(mass, J, q, hbar):
    w = 2 * J * math.sin(q/2)**2
    energy = math.hypot(mass, 2 * J * math.sin(q/2))
    return dict(energy=energy, pulse_time=math.pi*hbar/(2*energy),
                max_one_axis_probability=(w/energy)**2,
                average_probability=2*(w/energy)**2/3)


def sea_work(masses, J, q, L):
    # Sudden uniform link phase in a periodic cube. Count all three filled seas.
    shifted = np.array([q, 0, 0])
    total = 0.
    for mass in masses:
        for ix in itertools.product(range(L), repeat=3):
            k = 2*np.pi*np.array(ix)/L
            d = np.r_[mass, J*np.sin(k), 2*J*np.sin(k/2)**2]
            dk = np.r_[mass, J*np.sin(k+shifted), 2*J*np.sin((k+shifted)/2)**2]
            total += 4 * np.dot(d, d-dk) / np.linalg.norm(d)
    return total


def calculate():
    p = read(HERE/"inputs.json")
    hardware = HERE/p["hardware"]
    old = read(hardware)
    rung = read(hardware.parent/old["masses_from"])["internal_rung"]
    a, b = rung["diagonal"], rung["link_12"]
    c = math.sqrt(rung["links_13_23_squared"])
    masses = np.linalg.eigvalsh([[a,b,c],[b,a,c],[c,c,a]])
    mass = masses[0]
    J, q = p["bench_hopping_J"], p["q_axis_rad"]
    alpha, eta, beta = generators()
    taste = [1j*eta[(i+1)%3]@eta[(i+2)%3] for i in range(3)]
    eye = np.eye(8)
    sea = (eye-beta)/2
    direct = []
    pred = leak_scale(mass, J, q, 1.)
    for v in p["phase_rows"]:
        n = np.array(v)/np.linalg.norm(v)
        P = (eye+sum(ni*Gi for ni,Gi in zip(n,taste)))/2
        Q = eye-P
        assert np.allclose(P@P,P) and np.isclose(P.trace(),4)
        _, eigvecs = np.linalg.eigh(P@((eye+beta)/2)@P)
        state = eigvecs[:,-1]
        rho1 = np.outer(state,state.conj())
        obs = []
        for i in p["axes"]:
            H = mass*beta + J*np.sin(q)*alpha[i]+2*J*np.sin(q/2)**2*eta[i]
            e, vH = np.linalg.eigh(H)
            U = (vH*np.exp(-1j*e*pred["pulse_time"]))@vH.conj().T
            no_extra = np.trace(Q@U@sea@U.conj().T).real
            with_extra = np.trace(Q@U@(rho1+sea)@U.conj().T).real
            single = np.trace(Q@U@P@U.conj().T).real/4
            expected = pred["max_one_axis_probability"]*(1-n[i]**2)
            assert abs(with_extra-no_extra-expected)<1e-12
            assert abs(single-expected)<1e-12
            obs.append(0.0 if abs(with_extra-no_extra)<1e-14 else with_extra-no_extra)
        assert abs(np.mean(obs)-pred["average_probability"])<1e-12
        direct.append(dict(axis_n=list(n), leakage=list(obs)))
    thermal = read(HERE/p["heating_test"])
    B = thermal["minimum_hopping_MeV"]
    m_e = old["electron_rest_MeV"]
    bound = math.sqrt(16*math.log(2/p["tail_probability"])/p["attempts_per_sea_setting"])
    return dict(bench=pred, softened_by_phase_budget=pred["average_probability"]*math.cos(p["clock_phase_error_rad"])**2,
                finite_box_edge_cells=4, filled_three_flavour_sea_switch_work=sea_work(masses,J,q,4),
                statistical_halfwidth_two_sea_means=bound,
                bench_rows=direct,
                physical_pc2=leak_scale(m_e,B,p["physical_momentum_MeV"]/B,p["hbar_MeV_s"]),
                physical_axis_quarter=leak_scale(m_e,B,q,p["hbar_MeV_s"]),
                physical_quarter_pc_MeV=q*B)


def compare(a,b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(x,b[k]) for k,x in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=0.)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert compare(result,read(HERE/"results.json"))
        print("3675 three-axis leakage, filled sea and finite budget checked")
    else:
        print(json.dumps(result,indent=2))
