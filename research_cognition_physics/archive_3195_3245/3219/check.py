"""Two-orbital collision, molecular force, and energy returned by relative motion."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
H = CFG["h_J_s"]
C = H / (4 * math.pi**2 * CFG["atomic_mass_kg"] * CFG["yb173_mass_u"] * CFG["bohr_radius_m"]**2)


def features(a_plus, a_minus, slope):
    a_mean = (a_plus + a_minus)/2
    pole = C / (a_mean**2 * slope)
    zero = C * (a_mean / (a_plus * a_minus))**2 / slope
    return np.array([pole, zero])


def inverse_lengths():
    rotation = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    return rotation @ np.diag([1/CFG["a_plus_a0"], 1/CFG["a_minus_a0"]]) @ rotation.T


def range_features(slope):
    # The short-distance collision energy is measured from the mean threshold.
    from numpy.polynomial import Polynomial
    plus_r, minus_r = CFG["leading_effective_ranges_a0"]
    x = Polynomial([0,1])
    a = 1/CFG["a_plus_a0"] + plus_r/4 * x*x
    b = 1/CFG["a_minus_a0"] + minus_r/4 * x*x
    fields = []
    for condition in (x*(a+b) - 2*a*b, x-(a+b)/2):
        roots = [z.real for z in condition.roots() if abs(z.imag)<1e-12 and z.real>0]
        s = min(roots)
        fields.append(C*s*s/slope)
    return fields


def shallow_bound(gap, inverse_a):
    def boundary(b):
        c = math.sqrt(b*b + gap/C)
        return np.diag([b,c]) - inverse_a
    lower, upper = 0.0, np.max(np.linalg.eigvalsh(inverse_a))
    assert np.linalg.eigvalsh(boundary(lower))[-1] < 0
    for _ in range(70):
        mid = (upper + lower) / 2
        if np.linalg.eigvalsh(boundary(mid))[-1] > 0:
            upper = mid
        else:
            lower = mid
    b = (upper + lower)/2
    c = math.sqrt(b*b + gap/C)
    vals, vecs = np.linalg.eigh(boundary(b))
    assert abs(vals[-1]) < 1e-15
    norms = vecs[:,-1]**2 / [b,c]
    return -C*b*b, norms[1]/sum(norms)


def outgoing(energy, gap, inverse_a):
    k = np.sqrt(np.array([energy, energy - gap])/C)
    j = 1j*np.diag(k)
    refl = np.linalg.solve(inverse_a+j, j-inverse_a)
    flux = np.sqrt(k[:,None]/k[None,:])*refl
    assert np.max(np.abs(flux.conj().T @ flux - np.eye(2))) < 1e-12
    return abs(flux[1,0])**2


def calculate():
    p = CFG["proposed"]
    m = p["delta_m"]
    slope = m * CFG["slope_Hz_G_m"]
    gap = slope * p["field_G"]
    central = features(CFG["a_plus_a0"], CFG["a_minus_a0"], slope)
    box = [features(CFG["a_plus_a0"]+x*CFG["a_plus_width"],
                    CFG["a_minus_a0"]+y*CFG["a_minus_width"],
                    slope+m*z*CFG["slope_width"]) for x,y,z in itertools.product((-1,1), repeat=3)]
    K = inverse_lengths()
    mean, diff = K[0,:]
    for B, expected in zip(central, (0,1)):
        s = math.sqrt(B*slope/C)
        if expected == 0:
            assert abs(mean+diff**2/(s-mean)) < 1e-15
        else:
            assert abs(s-mean) < 1e-15
    energy, pc = shallow_bound(gap,K)
    derivative = (shallow_bound(gap+.1,K)[0] - shallow_bound(gap-.1,K)[0])/.2
    assert abs(derivative-pc) < 1e-8
    lo,hi = p["incident_energy_Hz"]
    def window(n):
        x, w = leggauss(n)
        points = (lo+hi + x*(hi-lo))/2
        return w @ [outgoing(e,gap,K) for e in points] / 2
    prob = window(24)
    assert abs(prob-window(12)) < 1e-12
    assert abs(outgoing((lo+hi)/2,gap,np.eye(2)*mean)) < 1e-15
    thermal_min, width = CFG["benchmarks"]["thermalization_min_G"]
    conservative_energy = (thermal_min-width - np.max(box,axis=0)[1])*(slope-m*CFG["slope_width"])
    return {"threshold_pole_G":round(central[0],6), "threshold_zero_G":round(central[1],6),
            "leading_range_threshold_pole_zero_G":np.around(range_features(slope),6).tolist(),
            "required_energy_for_constant_contact_minimum_Hz":round((thermal_min-central[1])*slope,6),
            "conservative_minimum_required_band_top_Hz":round(conservative_energy,6),
            "single_printed_width_parameter_box_G":np.around([np.min(box,axis=0),np.max(box,axis=0)], 6).tolist(),
            "threshold_fields_by_spin_difference": {str(d):np.around(central*m/d, 5).tolist() for d in [1,3,5]},
            "bound_energy_relative_to_open_Hz": round(energy,6), "closed_channel_fraction":round(pc,8),
            "molecular_energy_slope_Hz_per_G":round(pc*slope,7),
            "molecular_extra_force_N":float(f"{-H*pc*slope*p['field_gradient_G_m']:.9g}"),
            "channel_gap_Hz":gap, "mean_inelastic_s_wave_flux_fraction":round(prob,9),
            "mean_internal_energy_gain_Hz_per_incident_s_wave":round(prob*gap,7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "results.json"
    results = calculate()
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == results
    else:
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

