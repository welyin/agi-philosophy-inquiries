"""Full local star, missing neighbors and mechanical stress at fixed detuning."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"


def compute(c):
    z, s, omega = c["ports"], c["test_distance"], np.sqrt(np.e)
    delta = omega * np.exp(-c["detuning_calibration_distance"]**2 / 2)
    hop = lambda d: omega * np.exp(-d*d/2)
    def cost(q, d):
        g = d * hop(d)
        star = np.diag([0.0] + [delta]*q)
        star[0, 1:] = g
        star[1:, 0] = g
        lo = np.linalg.eigvalsh(star)[0]
        np.testing.assert_allclose(lo, (delta-np.sqrt(delta**2 + 4*q*g*g))/2)
        return float(lo)
    t = hop(s)
    energies = [cost(q, s) for q in range(z+1)]
    lost = np.diff(-np.array(energies))
    assert np.all(np.diff(lost) < 0) and min(lost) > t
    def full(d):
        return z*hop(d) + cost(z,d)
    d6 = np.sqrt(delta**2+4*z*(s*t)**2)
    analytic = z*s*t*(-1+2*t*(s*s-1)/d6)
    h = c["difference_step"]
    central = (full(s+h)-full(s-h))/(2*h)
    np.testing.assert_allclose(central, analytic, rtol=2e-6)
    offsets = [(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]
    patches = {}
    for r in c["patch_radii"]:
        sites={(i,j) for i in range(-r,r+1) for j in range(-r,r+1)
               if abs(i+j)<=r}
        degrees = [sum((i+a,j+b) in sites for a,b in offsets) for i,j in sites]
        missing = sum(z-q for q in degrees)
        excess = sum(energies[q]-energies[z] for q in degrees)
        assert missing == 6*(2*r+1)
        assert excess >= min(lost)*missing - 1.e-11
        patches[str(r)]=dict(nodes=len(sites),missing=missing,trial_excess_per_node=excess/len(sites))
    return dict(detuning=delta, hop=t, bulk_per_node=full(s),
                least_bond_gain_over_hop=min(lost)/t,
                surface_lower_per_directed_missing=(min(lost)-t),
                uniform_derivative=analytic, finite_difference=central, patches=patches)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
