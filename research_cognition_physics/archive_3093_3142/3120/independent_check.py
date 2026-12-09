"""Free two-body centre of mass and a continuous double well. Units hbar=mu=1."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def root_below_first_pole(func):
    low, high = 0., 1.-1e-12
    assert func(low) < 0 < func(high)
    for _ in range(60):
        mid = (high+low)/2
        if func(mid) > 0:
            high = mid
        else:
            low = mid
    return (high+low)/2


def box_spectrum(n):
    length, points = 8., 8*n
    x = length*((np.arange(points)+.5)/points-.5)
    k = np.pi*np.arange(1, n+1)/length
    basis = np.sqrt(2/points)*np.sin(np.outer(x+length/2, k))
    potential = 3.5*(x*x-1)**2
    energies, states = np.linalg.eigh(np.diag(k*k/2)+(basis.T*potential)@basis)
    gaps = energies[1:]-energies[0]
    ket_dipole = basis.T@(x*(basis@states[:,0]))
    strength = 2*gaps*(states[:,1:].T@ket_dipole)**2
    assert abs(sum(strength)-1) < 1e-8
    assert strength[1] < 1e-19
    return gaps, strength


def calculate(n):
    gaps, strength = box_spectrum(n)
    mass_ratio = 1/3
    ratios = gaps/gaps[0]
    lowest = strength[0]
    higher_edge = ratios[2]

    def factor(z, r):
        return z*z/(r*r-z*z)

    def whole(z):
        return -1+mass_ratio*np.dot(strength, factor(z,ratios))

    def lower(z):
        return -1+mass_ratio*lowest*factor(z,1.)

    def upper(z):
        return lower(z)+mass_ratio*(1-lowest)*factor(z,higher_edge)

    low, value, high = map(root_below_first_pole, (upper,whole,lower))
    assert low <= value <= high
    signs = [float(whole(z)) for z in (.85,.98)]
    assert signs[0] < 0 < signs[1]
    return {"first_line": float(gaps[0]), "first_strength": float(lowest),
            "second_bright_frequency_over_first":float(higher_edge),
            "forecasts_mechanical_zero_over_first": [low,high],
            "full_mechanical_zero_over_first":value,
            "response_at_0p85_and_0p98":signs,
            "two_level_forced_to_saturate_TRK_predicted_zero":1/math.sqrt(1+mass_ratio)}


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(x) for x in obj]
    return float(format(obj,".9g"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=calculate(72)
    comparison=calculate(48)
    assert abs(result["full_mechanical_zero_over_first"]-comparison["full_mechanical_zero_over_first"]) < 1e-10
    result=rounded(result)
    path=ROOT/"independent_results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
        print("3120 two-body recoil zero and optical remainder interval verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
