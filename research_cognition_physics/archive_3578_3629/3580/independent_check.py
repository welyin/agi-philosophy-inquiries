"""Distinguish twist of the original hopping from translation of the released support."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

def compute(cfg):
    static=json.loads((HERE/cfg["parent_results"]).read_bytes())
    a=static["selected_spacing_in_s"]
    t=static["hop_at_selected_spacing"]
    mass=cfg["release_mass_per_node"]
    # One real sender can move around this torus; each move carries its partner.
    sides=5
    p0=np.arange(sides*sides).reshape(sides,sides)
    dirs=np.array([[1.,0.],[.5,np.sqrt(3)/2],[-.5,np.sqrt(3)/2]])
    shifts=[(1,0),(0,1),(-1,1)]
    def low(k):
        h=np.eye(p0.size,dtype=complex)*6*t
        for n,shift in zip(dirs,shifts):
            p1=np.roll(p0,shift,(0,1))
            term=-t*np.exp(1j*a*(k@n))
            h[p0,p1]+=term
            h[p1,p0]+=term.conjugate()
        return np.linalg.eigvalsh(h)[0]
    directions={}
    for angle in (0,17,62):
        v=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        h=.001
        inverse_mass=(low(v*h)+low(-v*h)-2*low(v*0))/h**2
        np.testing.assert_allclose(inverse_mass,3*t*a*a,rtol=3e-7)
        directions[str(angle)]=inverse_mass
    mm=1/(3*t*a*a)
    return dict(spacing=a,hop=t,dilute_band_mass=mm,dilute_twist_curvatures=directions,
                fully_occupied_twist_curvature=0,
                sample_release_mass=mass,
                speed_multiplier_if_mass_set_to_dilute_band=np.sqrt(mass/mm),
                impulse_center_displacement_ratio_if_mass_doubled=.5)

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
