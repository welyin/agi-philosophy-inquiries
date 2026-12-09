"""Long-wavelength damped response from the independent neutral-gas calibration."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

def compute(cfg):
    nu=cfg["epstein_drag_per_s"]
    wavelength=28.
    k=2*np.pi/wavelength
    out={}
    times=np.linspace(0,.3,3001)
    for name,c,err in zip(("longitudinal","transverse"),cfg["pulse_CL_CT_mm_s"],cfg["pulse_widths_mm_s"]):
        def ret(speed, time):
            omega2=(speed*k)**2
            w=np.lib.scimath.sqrt(omega2-(nu/2)**2)
            u=np.exp(-nu*time/2)*np.sin(w*time)/w
            v=np.exp(-nu*time/2)*np.cos(w*time)-nu/2*u
            return u.real,v.real
        u,v=ret(c,times)
        w0=c*k
        energy=v*v+(w0*u)**2  # initial unit impulse, normalize to initial energy
        dt=times[1]-times[0]
        diss=nu*dt*np.sum(v[1:]**2+v[:-1]**2)
        assert abs(energy[-1]+diss-1)<2e-7
        low,high=4*np.pi*(c-err)/nu,4*np.pi*(c+err)/nu
        assert (low>wavelength if name=="longitudinal" else high<wavelength)
        out[name]=dict(wavelength_at_critical_damping_mm=4*np.pi*c/nu,
            interval_at_quoted_speed_width=[low,high],
            oscillatory=bool(w0>nu/2),
            retarded_displacement_at_9_frames_s=u[-1],
            velocity_ratio_at_9_frames=v[-1],energy_fraction_at_9_frames=energy[-1],
            dissipated_fraction=diss)
    return dict(spacing_mm=cfg["spacing_mm"],sample_diameter_mm=50.,wavelength_mm=wavelength,
                ka=k*cfg["spacing_mm"],neutral_drag_inverse_s=nu,snapshot_seconds=times[-1],modes=out)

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
