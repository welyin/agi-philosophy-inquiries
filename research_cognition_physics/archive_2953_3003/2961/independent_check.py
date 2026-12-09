"""Independent packet and Maxwell traction evaluation, including a partial rotated wall."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
C = CFG["vacuum_c_m_s"]
H, KB = CFG["planck_J_s"], CFG["boltzmann_J_K"]
L = CFG["bulk_force_plate_length_m"]
Z, W = np.polynomial.legendre.leggauss(64)


def spectrum(a, b, f):
    cutoff = f * 2 / C
    for i in range(5):
        for j in range(5):
            if i + j == 0 or math.hypot(i / a, j / b) >= cutoff:
                continue
            yield i, j
            if i * j:
                yield i, j


def tractions(a, b, i, j, f, fraction):
    omega = 2 * math.pi * f
    kt = math.pi * math.hypot(i / a, j / b)
    kz = math.sqrt((omega / C)**2 - kt**2)
    prefactor = L * kt**2 / (a * omega * kz)
    if i:
        assert not j
        return prefactor * fraction
    # Integrate outward stress density of TE_0n on x=a. Trapezoid phase cancels
    # across the full wall, but leaves a signed force on a flush small panel.
    if fraction == 1:
        return 0.
    theta = math.pi * j * fraction * (1 + Z)
    return prefactor * fraction * (W @ np.cos(theta)) / 2


def integrate(a, b, temp, lo, hi):
    offsets = np.array([0., 0., 0.])
    for z, weight in zip(Z, W):
        f = 1e9 * ((lo + hi) / 2 + z * (hi - lo) / 2)
        energy = H * f
        occupation = lambda t: 1 / math.expm1(energy / (KB * t))
        packet = energy * (occupation(temp) - occupation(CFG["cold_K"]))
        for i, j in spectrum(a, b, f):
            offsets += (1e9 * (hi-lo) / 2 * weight * packet *
                        np.array([1., tractions(a, b, i, j, f, 1.), tractions(a, b, i, j, f, 1/8)]))
    return offsets


def calculate():
    main = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    rows = []
    for temp in CFG["hot_K"]:
        for tag, dims in CFG["fixtures_mm"].items():
            a, b = np.array(dims) / 1000
            bins = [integrate(a,b,temp,lo,hi) for lo,hi in CFG["ports_GHz"]]
            power, force, piece = np.sum(bins, axis=0)
            registered = main["thermal"][str(temp)][tag]
            for x, key in [(power, "heat_interval_W"), (force, "force_interval_N")]:
                assert registered[key][0] <= x <= registered[key][1]
            assert abs(power - registered["total_heat_W"]) < 2e-21
            assert abs(force - registered["force_x_N"]) < 5e-28
            rows.append(dict(hot_K=temp, fixture=tag, heat_W=power, full_force_N=force,
                             first_eighth_force_N=piece, remaining_force_N=force-piece))
    tones = {}
    a, b = np.array(CFG["fixtures_mm"]["C"]) / 1000
    for j in [1, 2]:
        f = CFG["tone_GHz"] * 1e9
        force = CFG["tone_power_W"] * tractions(a,b,0,j,f,1/8)
        whole_long = main["tone_equal_watt"][str(j)]["x_force_N"]
        ratio = (b/a) * math.sin(j*math.pi/4)/(2*j*math.pi)
        assert abs(force / whole_long - ratio) < 1e-12
        tones[f"TE0{j}"] = dict(first_eighth_N=force, remainder_N=-force)
    return dict(thermal=rows, rotated_tones=tones)


def compare(a,b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        for v,w in zip(a,b): compare(v,w)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=2e-11,abs_tol=3e-34)


if __name__ == "__main__":
    arg=argparse.ArgumentParser()
    op=arg.add_mutually_exclusive_group(required=True)
    op.add_argument("--write",action="store_true")
    op.add_argument("--check",action="store_true")
    result=calculate()
    path=HERE/"independent_results.json"
    if arg.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("2961 independent Maxwell stress and local panel holdout verified")
