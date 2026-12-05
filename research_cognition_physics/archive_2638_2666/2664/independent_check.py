"""Exact work of counted pressure transfers and coherent comparison of two routes."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
N = 8
DIRECT = [(0,1)] * 3
WIND = [(0,1)] * 2 + [(e,-1) for e in range(7,0,-1)]


def move(path,n,total):
    flux = np.full(N,n,dtype=int)
    budget = total - int(flux@flux)
    minimum = budget
    for edge,direction in path:
        cost = 2*direction*int(flux[edge])+1
        budget -= cost
        flux[edge] += direction
        minimum = min(minimum,budget)
        assert budget + int(flux@flux)==total
    assert minimum >= 0
    return flux,budget


def visibility(tagged):
    labels = np.arange(-2,3)
    wave = np.sin(np.arange(1,6)*np.pi/6)
    wave /= np.linalg.norm(wave)
    outputs = []
    for path in [DIRECT,WIND]:
        state = {}
        for n,amplitude in zip(labels,wave):
            f,budget = move(path,n,100)
            key = (tuple(f),budget,n if tagged else 0)
            state[key] = amplitude
        outputs.append(state)
    overlap = sum(v*outputs[1].get(k,0.) for k,v in outputs[0].items())
    variance = np.sum(labels**2*wave**2) - np.sum(labels*wave**2)**2
    return float(overlap),float(variance)


def run():
    v,gamma = Fraction(4,5),Fraction(5,3)
    packet_u = 4*gamma*v*v/2
    assert 3*4*gamma == 20 and 3*packet_u == Fraction(32,5)
    fa,wa = move(DIRECT,0,100)
    fb,wb = move(WIND,0,100)
    div = np.roll(fa,1)-fa
    assert np.all(fa-fb==1) and np.array_equal(div,np.roll(fb,1)-fb)
    assert list(div)==[-3,3,0,0,0,0,0,0]
    residue = sum(int(i*x) for i,x in enumerate(div))%N
    assert residue==int(fa.sum())%N
    green = fa - fa.mean()
    energies = [int((fa+r)@(fa+r)) for r in range(-6,7)]
    rounding = Fraction(min(energies)) - Fraction(float(green@green))
    assert rounding==Fraction(9,8)
    assert min(energies)==9 and int(fb@fb)==11 and wa-wb==2
    vis,variance = visibility(False)
    recorded,_ = visibility(True)
    assert np.isclose(vis,np.cos(np.pi/6)) and recorded==0
    upper = 2*np.sqrt(variance/(1+4*variance))
    assert vis<upper
    # Every zero-sum two-site transfer for these ring sizes obeys the exact residue formula.
    for size in range(3,22):
        for distance in range(1,size):
            for count in range(1,8):
                f = np.zeros(size,dtype=int)
                f[:distance] = count
                n_float = count*distance/size
                f_min = f - round(n_float)
                ideal = f - n_float
                assert abs(f_min@f_min-ideal@ideal-size*(n_float-round(n_float))**2)<1e-10
    return dict(symmetric_packet_pressure=str(packet_u),replaced_rest_particles=20,
                pressure_moved=str(3*packet_u),constraint_quantum_squared_over_2C_for_C1=str(packet_u**2),
                final_divergence_packets=div.tolist(),dipole_residue=residue,
                clockwise_edge_counts=fa.tolist(),alternative_edge_counts=fb.tolist(),
                real_green_energy="63/8",integer_minimum_energy=min(energies),
                excess_energy=str(rounding),route_energies=[int(fa@fa),int(fb@fb)],
                transition_work_difference=wa-wb,
                harmonic_input_variance=round(variance,10),
                registered_energy_shell=100,unregistered_partner_visibility=round(vis,10),
                orthogonal_partner_record_visibility=recorded,
                variance_visibility_upper=round(upper,10))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    encoded=json.dumps(run(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if json.loads(target.read_text(encoding="utf-8"))!=json.loads(encoded):
            raise SystemExit("stored results differ")
    else:
        target.write_text(encoded,encoding="utf-8")
    print("2664 independent PASS",hashlib.sha256(encoded.encode()).hexdigest()[:12])
