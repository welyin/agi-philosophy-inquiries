"""Step response between a conserved source and a clock sensitive to coherent role exchange."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def response(h, source, meter, time, threshold):
    energies, modes = np.linalg.eigh(h)
    left, right = modes.conj().T@meter, modes.conj().T@source
    cross = left.conj()*right
    first_a = float(np.sum(energies*np.abs(right)**2))
    first_b = float(np.sum(energies*np.abs(left)**2))
    geometric_mean = math.sqrt(first_a*first_b)
    contact = -2*sum(cross.imag)
    chi = float(2*np.sum(cross.real/energies))
    fast = energies>=threshold
    delta = float(2*sum((cross.real*2*np.sin(energies*time/2)**2
                         -cross.imag*np.sin(energies*time))/energies))
    short_bound = abs(contact)*time+geometric_mean*time*time
    assert abs(delta)<=short_bound+1e-12
    fast_value = float(2*np.sum(np.abs(cross[fast].real)/energies[fast]))
    fast_bound = 2*geometric_mean/threshold**2
    assert fast_value<=fast_bound+1e-12
    return dict(static=chi, static_from_matrix=float(2*np.vdot(meter,np.linalg.solve(h,source)).real),
                first_source=first_a, first_meter=first_b, contact=float(contact),
                fraction_after_step=delta/chi, fraction_bound=short_bound/abs(chi),
                highband_signed_static=float(2*np.sum(cross.real[fast]/energies[fast])),
                fast_absolute_fraction=fast_value/abs(chi), fast_bound_fraction=fast_bound/abs(chi))


def calc():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    x = np.array([1.+0j,0j])
    meter = np.array([1.,complex(cfg["clock_in_phase"],cfg["clock_in_quadrature"])])
    rows = []
    for length in cfg["boxes"]:
        q = 2*np.pi/length
        lap = 4*np.sin(q/2)**2
        h = np.array([[cfg["lower_hop"]*lap, cfg["cross_hop"]*lap],
                      [cfg["cross_hop"]*lap, cfg["onsite_gap"]+cfg["upper_hop"]*lap]])
        r = response(h, x, meter, length/cfg["comparison_speed"], cfg["comparison_speed"]*q)
        assert math.isclose(r["static"],r["static_from_matrix"],rel_tol=1e-10)
        assert abs(r["contact"])<1e-13
        rows.append(dict(length=length, q2_static=q*q*r["static"], **r))
    # The second port in an actual two-role atom can also be driven by sigma_y.
    # With that source the clock has an equal-time in-phase commutator.
    t = 1.e-6
    pulse = response(h, np.array([0.,1j]), meter, t, .5)
    measured = pulse["static"]*pulse["fraction_after_step"]/t
    assert abs(measured-pulse["contact"])<2e-5 and abs(measured)>1
    return dict(cross=rows, noncommuting_pulse=dict(elapsed=t, measured_slope=measured,
                                                    commutator=pulse["contact"]))


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-8, abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    output = calc()
    dest = HERE/"results.json"
    if parser.parse_args().check:
        assert close(output, json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")
    print(json.dumps(output))
