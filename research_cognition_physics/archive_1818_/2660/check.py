"""The two measured finite kernels, an elastic transducer, and indistinguishable wall loads."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
PARAM = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("screens_2659", BASE.parent / "2659/check.py")
screens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screens)
cuts = screens.cut


def kernel(wave, use_screens):
    value = cuts.multiplier(wave[:3])
    return value * screens.shear_multiplier(wave) if use_screens else value


def photon_witness(m, n, use_screens):
    rays = np.column_stack((cuts.NULL, np.zeros(8)))
    filtered = 0j
    raw = 0j
    deviation_bound = 0.
    for wave, stress in screens.stress_fourier(m, n):
        readings = np.einsum("ia,ab,ib->i", rays, stress, rays)
        amplitude = cuts.witness(wave[:3], readings)
        raw += amplitude
        filtered += amplitude * kernel(wave, use_screens)
        variance = 2 * cuts.SETTINGS["null_segment_over_L"]**2 / 9
        if use_screens:
            variance += screens.PARAMS["shear_length_over_L"]**2 / 9
        deviation_bound += abs(amplitude) * min(1., variance * (wave[1:] @ wave[1:]))
    assert abs(raw.imag) + abs(filtered.imag) < 1.e-11
    assert abs(raw-filtered) <= deviation_bound + 1.e-12
    return float(filtered.real), float(raw.real), float(deviation_bound)


def two_modes(use_screens):
    k1 = 2 * np.pi
    low, high = (kernel(np.array([0., j*k1, 0., 0.]), use_screens) for j in (1, 2))
    mixed = kernel(np.array([0., 2*k1, k1, 0.]), use_screens)
    matter = np.array([photon_witness(m, n, use_screens)[0] for m, n in [(2, 1), (1, 2)]])
    assert np.allclose(matter, [.6 * high + mixed/np.pi, -.45*low], rtol=0, atol=1.e-12)
    measured_ratio = -matter[1]/matter[0]
    lower = .5 * low/high
    assert mixed/high > .3 * np.pi and lower > measured_ratio
    # Raychaudhuri/boost kernel variance and the two +/- screen rays per spatial axis.
    loss = (2*cuts.SETTINGS["null_segment_over_L"]**2 +
            int(use_screens)*screens.PARAMS["shear_length_over_L"]**2) * 5*k1**2/9
    assert 1-loss > .3*np.pi
    # Give the best lower bound if neither geometry measurement can be fitted exactly.
    minimax = (lower*matter[0] + matter[1]) / (1 + lower)
    examples = []
    for b in PARAM["ratio_Bk1sq_over_K"]:
        ratio = lower * (1 + 4*b)/(1 + b)
        examples.append([b, round(ratio,10)])
    return {"source": np.round(matter,10).tolist(), "source_abs_ratio": round(measured_ratio,10),
            "min_strip_abs_ratio": round(lower,10), "positive_compliance_examples":examples,
            "unresolved_signal_if_210_exact":round(lower*matter[0]+matter[1],10),
            "best_common_scale_max_error_lower_bound":round(minimax,10),
            "mixed_filter_lower_bound":round(1-loss,10)}


def wall_profiles(modes, probabilities, samples):
    profiles = np.zeros((2, len(samples)))
    for (m,n), p in zip(modes, probabilities):
        energy = np.hypot(m,n)/np.sqrt(5.)
        for axis, (normal, tangent) in enumerate(((m,n),(n,m))):
            profiles[axis] += (p*energy * normal**2/(m*m+n*n) *
                               (1 - np.cos(2*np.pi*tangent*samples)))
    return profiles


def cycle():
    forward = PARAM["mode_cycle"]
    reverse = [(n,m) for m,n in forward]
    energies = np.array([np.hypot(m,n)/np.sqrt(5.) for m,n in forward])
    weights = np.array([np.hypot(m,n)/(m*n)**2 for m,n in forward])
    weights /= weights.sum()
    assert np.allclose(energies, [np.hypot(m,n)/np.sqrt(5.) for m,n in reverse])
    x = np.linspace(0,1,479)
    difference = abs(wall_profiles(forward, weights,x)-wall_profiles(reverse, weights,x)).max()
    assert difference < 1.e-12
    results = {}
    for use_screens, name in ((False,"2657"),(True,"2659")):
        means = []
        for modes in (forward,reverse):
            values = np.array([photon_witness(m,n,use_screens) for m,n in modes])
            means.append((weights*energies) @ values)
        gap = means[0][0]-means[1][0]
        strict = abs(means[0][1]-means[1][1]) - means[0][2]-means[1][2]
        assert abs(gap) >= strict > 0.
        results[name] = {"two_source_witnesses":np.round(np.array(means)[:,0],10).tolist(),
                         "absolute_difference":round(abs(gap),10),
                         "minimum_worst_error":round(abs(gap)/2,10),
                         "analytic_gap_lower_bound":round(strict,10)}
    return {"probabilities":np.round(weights,10).tolist(),
            "photon_energies_over_Delta":np.round(energies,10).tolist(),
            "max_lateral_pressure_difference":round(float(difference),12),"windows":results}


def energy_and_settling():
    params = PARAM["settling_example"]
    K, rho = params["K"],params["mass_density"]
    t = params["time_after_load"]
    rate = np.sqrt(K/rho)
    bounds = []
    for m,n in [(2,1),(1,2)]:
        k = 2*np.pi*m
        D = K*(1+m*m*params["Bk1sq_over_K"])
        A = n*n/(m*m+n*n)
        x = (np.arange(720)+.5)/720
        q = A/K - A*np.cos(k*x)/D
        dq = A*k*np.sin(k*x)/D
        B = (D-K)/k**2
        force = A*(1-np.cos(k*x))
        elastic = np.mean((K*q*q+B*dq*dq)/2)
        assert abs(np.mean(force*q)-2*elastic) < 1.e-12
        # Relative error of transient (q_tt - q_xx) cosine component after time t, c=1.
        bounds.append(round((1+D/rho/k**2)*(1+rate*t)*np.exp(-rate*t),12))
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = {"round":2660,"2657":two_modes(False),"2659":two_modes(True),
            "four_side_wall_countermodel":cycle(),"settling_bounds":energy_and_settling()}
    blob = json.dumps(data,indent=2,sort_keys=True)+"\n"
    path = BASE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("2660 replay mismatch")
    else:
        path.write_text(blob,encoding="utf-8")
    print("2660 main",hashlib.sha256(blob.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
