"""Compact total charge and a local transfer operator on a finite two-conductor line."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def ladder(length, ends, cells, speed, unit):
    dx = length/cells
    cap = np.full(cells+1, dx)
    cap[0],cap[-1] = dx/2+ends[0], dx/2+ends[1]
    grad = np.diff(np.eye(cells+1),axis=0)
    kernel = grad.T @ grad * (speed*speed/dx)
    normalized = kernel / np.sqrt(np.outer(cap,cap))
    squares, vectors = np.linalg.eigh(normalized)
    frequencies = np.sqrt(squares[1:])
    profiles = vectors / np.sqrt(cap[:,None])
    assert np.max(np.abs(abs(profiles[:,0])-1/math.sqrt(sum(cap)))) < 2.e-9
    ac = profiles[:,1:]
    ports = []
    for s in (0,-1):
        mean_number = unit**2*ac[s]**2/(2*frequencies)
        no_photon = math.exp(-sum(mean_number))
        zero_energy = unit**2/(2*sum(cap))
        mean_energy = zero_energy + np.dot(mean_number,frequencies)
        assert math.isclose(mean_energy,unit**2/(2*cap[s]),rel_tol=3.e-10)
        rows = []
        for t_units in (0.,.8,1.,1.2,2.):
            voltage = unit/sum(cap) + unit*ac @ (ac[s]*np.cos(frequencies*t_units*length/speed))
            assert abs(cap @ voltage - unit) < 1.e-8
            rows.append([float(voltage[0]),float(voltage[-1])])
        assert abs(rows[0][s] - unit/cap[s]) < 2.e-8
        ports.append({"elastic_weight":no_photon,"first_sideband_weight":no_photon*mean_number[0],
                      "fifth_sideband_weight":no_photon*mean_number[4],"mean_ac_quanta":float(sum(mean_number)),
                      "mean_input_energy":float(mean_energy),"dc_energy":zero_energy,
                      "end_voltages_at_tu_over_L_0_08_1_12_2":rows})
    assert np.allclose(np.array(ports[0]["end_voltages_at_tu_over_L_0_08_1_12_2"])[:,1],
                       np.array(ports[1]["end_voltages_at_tu_over_L_0_08_1_12_2"])[:,0],atol=1.e-10)
    # For a selected elastic transition the charge-only line potential and force involve all capacitors.
    return {"cells":cells,"ends":ends,"first_fifth_angular_frequencies":frequencies[[0,4]].tolist(),
            "left_right_injections":ports,"elastic_outward_force":unit**2/(2*sum(cap)**2)}


def calculate():
    base = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    hinge = json.loads((HERE/base["hinge"]).read_text(encoding="utf8"))
    length = math.sqrt(8/3)*hinge["outer_length"]
    speed = hinge["quantum_energy_times_length"]/math.pi
    unit = math.sqrt(2*base["charge_energy_times_length"])
    return {"hbar":1,"differential_capacitance_per_length":1,"length":length,"wave_speed":speed,
            "unit_charge":unit,"ladders":[ladder(length,ends,n,speed,unit)
                for ends in base["end_lengths"][1:] for n in (24,96,192)]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3.e-8,abs_tol=5.e-9)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    data = calculate()
    target = HERE/"independent_results.json"
    if p.parse_args().check:
        assert same(data,json.loads(target.read_text(encoding="utf8")))
        print("3435 charge-conserving local transfer, oscillator sidebands and two-end voltages verified")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
