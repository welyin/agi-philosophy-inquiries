"""Independent eigenvalues, calorimetry, and isothermal force for two clock sites."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def levels(a, b, angle):
    hop = a+b*np.exp(1j*angle)
    return np.linalg.eigvalsh([[0,hop.conjugate()],[hop,0]])


def free_energy(energies, temperature):
    head = float(np.min(energies))
    return head-temperature*np.log(np.sum(np.exp(-(energies-head)/temperature)))


def curvature(fun, step):
    return (-fun(2*step)+16*fun(step)-30*fun(0)+16*fun(-step)-fun(-2*step))/(12*step**2)


def calc():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    a, b = cfg["two_paths"]
    angle = cfg["phase"]
    one = levels(a,b,angle)
    step = cfg["difference_step"]
    differential = lambda t: (levels(a,b,angle+t)[:,None]+levels(a,b,angle-t)[None,:]).ravel()
    gap = one[1]-one[0]
    def clock_ratio(t):
        branch = levels(a,b,angle+t)
        return (branch[1]-branch[0])/gap
    slope = (clock_ratio(step)-clock_ratio(-step))/(2*step)
    assert abs(slope+1/math.sqrt(3))<2e-6
    rows = []
    for temp in cfg["temperatures"]:
        beta = 1/temp
        p = np.exp(-one/temp)
        p /= sum(p)
        mean = float(p@one)
        capacity = float(p@((one-mean)**2))/temp**2
        frozen = lambda x: float(np.kron(p,p)@differential(x))
        iso = lambda x: float(free_energy(differential(x),temp))
        measured_iso = curvature(iso,step)
        measured_frozen = curvature(frozen,step)
        predicted = -2*beta/math.cosh(math.sqrt(3)*beta)**2
        cooling_force = -math.tanh(math.sqrt(3)*beta)
        assert abs(measured_iso-predicted)<1e-8 and abs(measured_frozen)<1e-8
        assert abs((measured_frozen-measured_iso)-2*temp*capacity/3)<1e-8
        rows.append(dict(T=temp, heat_capacity_one=capacity, force_energy_derivative_one=-cooling_force,
                         frozen_curvature=measured_frozen, equilibrated_curvature=measured_iso,
                         curvature_from_calorimeter=-2*temp*capacity/3))
    return dict(gap=gap, clock_log_slope=-1/math.sqrt(3), temperatures=rows)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=8e-9)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result = calc()
    out = HERE/"results.json"
    if ap.parse_args().check:
        assert close(result,json.loads(out.read_bytes()))
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))
