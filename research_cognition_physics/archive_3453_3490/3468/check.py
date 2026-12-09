"""Exact two-orbital spectrum of the conserved density probe of a fixed-number condensate."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def simulate(length, cfg):
    q = 2*np.pi/length
    lap = 4*np.sin(q/2)**2
    a, b = cfg["lower_hop"], cfg["upper_hop"]
    gap, g = cfg["onsite_gap"], cfg["mixing"]
    assert a*gap>g*g
    h = np.array([[a*lap, 1j*g*np.sin(q)], [-1j*g*np.sin(q), gap+b*lap]])
    energies, modes = np.linalg.eigh(h)
    weights = np.abs(modes[0, :])**2
    assert min(energies)>0
    m1 = float(energies@weights)
    static = float(2*np.sum(weights/energies))
    assert abs(m1-a*lap)<1e-12
    inv = 2*(gap+b*lap)/(a*lap*(gap+b*lap)-g*g*np.sin(q)**2)
    assert math.isclose(static, inv, rel_tol=1e-12)
    v = cfg["readout_speed"]
    time = length/v
    fraction = float(4*np.sum(weights*np.sin(energies*time/2)**2/energies)/static)
    fast = energies>=v*q
    fast_static = float(2*np.sum(weights[fast]/energies[fast])/static)
    fast_bound = 2*m1/((v*q)**2*static)
    time_bound = m1*time*time/static
    assert 0<=fraction<=time_bound+1e-14 and fast_static<=fast_bound+1e-14
    return dict(length=length, q=q, energies=energies.tolist(), weights=weights.tolist(),
                first_moment=m1, q2_static=q*q*static, fast_static=fast_static,
                fast_fraction_bound=fast_bound, elapsed_one_crossing=time,
                fraction_after_one_crossing=fraction, finite_time_bound=time_bound,
                earliest_allowed_half_response=math.sqrt(cfg["desired_fraction"]*static/m1))


def calc():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    return [simulate(length, cfg) for length in cfg["boxes"]]


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = calc()
    dest = HERE/"results.json"
    if parser.parse_args().check:
        assert close(data, json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    print(json.dumps(data))
