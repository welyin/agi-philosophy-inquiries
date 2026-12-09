"""One spatial electron coordinate for charge transfer, force and mechanical dilation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def integral(index, kind):
    # Integrate cos(index*pi*s) times y, y² or cos²(pi*y), y=s-1/2.
    divisor = np.where(index == 0, 1., index * np.pi)**2
    sign = np.where(index % 2, -1., 1.)
    if kind == "position":
        return np.where(index == 0, 0., (sign-1)/divisor)
    if kind == "square":
        return np.where(index == 0, 1/12, (sign+1)/divisor)
    return np.where(index == 0, .5, np.where(abs(index) == 2, -.25, 0.))


def matrices(length, barrier, stiffness, half_count):
    n = np.arange(1,2*half_count+1)
    diff, total = n[:,None]-n, n[:,None]+n
    def project(kind):
        return integral(diff,kind) - integral(total,kind)
    position = length*project("position")
    square = length**2*project("square")
    kinetic = np.diag((n*np.pi/length)**2/2)
    return kinetic + barrier*project("barrier") + stiffness*square/2, position, 2*kinetic-stiffness*square


def zero_frequency(function, first_line):
    low, high = 0., first_line
    assert function(low) > 0
    for unused in range(64):
        mid = (low+high)/2
        if function(mid)>0:
            low = mid
        else:
            high = mid
    return (low+high)/2


def model(length, barrier, stiffness, count):
    h, z, stress = matrices(length,barrier,stiffness,count)
    e_even, even = np.linalg.eigh(h[::2,::2])
    e_odd, odd = np.linalg.eigh(h[1::2,1::2])
    ground = even[:,0]
    gaps = e_odd-e_even[0]
    dipoles = odd.T @ z[1::2,::2] @ ground
    weights = 2*dipoles**2/gaps
    fraction = weights[0]/sum(weights)
    spectral = lambda freq: sum(weights/(1-(freq/gaps)**2))
    z0 = 1-stiffness*spectral(0.)
    assert 0 < z0 < 1
    first, second = gaps[:2]
    def response(freq):
        return 1-stiffness*spectral(freq)
    root = zero_frequency(response, first)
    # Largest admissible tail response occurs if all omitted static weight is at gap 2.
    def largest_tail(freq):
        return 1-(1-z0)*(fraction/(1-(freq/first)**2)
                          + (1-fraction)/(1-(freq/second)**2))
    lo = zero_frequency(largest_tail,first)
    hi = first*np.sqrt(z0/(z0+(1-z0)*fraction))
    assert first*np.sqrt(z0) <= lo <= root + 1e-13 <= hi + 1e-13
    pressures = [float(ground @ stress[::2,::2] @ ground),
                 float(odd[:,0] @ stress[1::2,1::2] @ odd[:,0])]
    return {"length": length, "first_two_dipole_lines": [first,second], "static_charge_ratio":z0,
            "first_line_fraction_of_static_polarizability":fraction,
            "total_normalized_oscillator_sum":sum(2*gaps*dipoles**2),
            "single_line_zero_estimate": first*np.sqrt(z0),
            "two_readout_zero_interval":[lo,hi], "full_response_zero":root,
            "force_difference": pressures[1]-pressures[0],
            "effective_tunnel_strain_slope": (pressures[1]-pressures[0])/first,
            "ground_and_excited_dilation_forces":pressures}


def run(data):
    barrier = data["barrier_height"]
    stiffness = data["mechanical_stiffness"]+data["capacitive_stiffness"]
    counts = data["half_basis_counts"]
    def calculate(length):
        values = [model(length,barrier,stiffness,count) for count in counts]
        last, prior = values[-1], values[-2]
        for key in ("static_charge_ratio","force_difference","full_response_zero"):
            assert abs(last[key]-prior[key]) < 3e-8
        assert abs(last["total_normalized_oscillator_sum"]-1) < 1e-5
        h, pos, _ = matrices(length,barrier,stiffness,counts[-1])
        # The free-plate energy depends only on field squared and cancels in this mixed difference.
        def gs(x, field):
            return np.linalg.eigvalsh(h + (field-stiffness*x)*pos)[0] + stiffness*x*x/2-field*x
        eps = .0001
        mixed = -(gs(eps,eps)-gs(eps,-eps)-gs(-eps,eps)+gs(-eps,-eps))/(4*eps**2)
        assert abs(mixed-last["static_charge_ratio"]) < 3e-5
        lines = []
        for offset in (-eps,eps):
            shifted, _, _ = matrices(length*np.exp(offset),barrier,stiffness,counts[-1])
            lines.append(np.diff(np.linalg.eigvalsh(shifted)[:2])[0])
        assert abs((lines[0]-lines[1])/(2*eps)-last["force_difference"]) < 2e-7
        return {key:([round(float(v),8) for v in val] if isinstance(val,list)
                     else round(float(val),8)) for key,val in last.items()}
    return {"calibration_geometry":calculate(data["width"]),
            "held_out_geometry_same_capacitor_and_unaltered_barrier":calculate(data["second_width"]),
            "upper_energy_window": "below first dipole line; clamped plates and cold electron"}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
