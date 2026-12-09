"""Physical seam-twist spectroscopy of the finite polynomial two-electron sheet."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
settings = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
module = importlib.util.spec_from_file_location("published_sheet", HERE.parent / "3782" / "check.py")
sheet = importlib.util.module_from_spec(module)
module.loader.exec_module(sheet)


def small_tail_and_slope(x, n):
    """Binomial upper tail at -abs(x) and majority derivative at x."""
    p = (1 - abs(x)) / 2
    k = (n + 1) // 2
    if not 0 < p <= 0.5:
        raise ValueError("spectrum outside the polynomial input interval")
    log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    term = math.exp(log_comb + k * math.log(p) + (n-k)*math.log1p(-p))
    total = term
    slope = k * term / (2 * p)
    for j in range(k, n):
        term *= (n-j) / (j+1) * p / (1-p)
        total += term
        if term <= 1e-16 * total:
            break
    return total, slope


def hamiltonian(lattice, angles, currents=False):
    penalty = settings["band_penalty_over_interaction"]
    scale = settings["hofstadter_spectral_scale"]
    n = settings["majority_order"]
    edges = [np.exp(1j*t)*edge for t, edge in zip(angles, (lattice.edge_x, lattice.edge_y))]
    hopping = lattice.h0 + sum(edges) + sum(edges).conj().T
    eig, u = np.linalg.eigh(hopping)
    x = (eig + (1+math.sqrt(3))/2) / scale
    tail, slope = np.array([small_tail_and_slope(item, n) for item in x]).T
    f = np.where(x > 0, 1-tail, tail)
    h = lattice.pair_hamiltonian(penalty*(u*f)@u.conj().T) + np.diag(lattice.contact)
    if not currents:
        return h
    dx = x[:, None] - x
    near = abs(dx) < 1e-11
    diff = f[:, None] - f
    positive = (x[:, None] > 0) & (x > 0)
    diff[positive] = (tail - tail[:, None])[positive]
    divided = np.divide(diff, dx, out=np.zeros_like(diff), where=~near)
    divided[near] = ((slope[:, None] + slope)/2)[near]
    ops = []
    for edge in edges:
        derivative = 1j*(edge-edge.conj().T)
        one_body = u @ ((u.conj().T @ derivative @ u) * divided) @ u.conj().T
        ops.append(lattice.pair_hamiltonian(one_body * (penalty/scale)))
    return h, ops


def ground_projector(h):
    _, eig = np.linalg.eigh(h)
    return eig[:, :3] @ eig[:, :3].conj().T


def taper(delta, duration):
    """Fourier integral of the centered Hann envelope, time in h/V."""
    t = duration*delta
    return duration*(0.5*np.sinc(t)+0.25*np.sinc(t-1)+0.25*np.sinc(t+1))


def compute_one(sign):
    lattice = sheet.ChargedSheet(*settings["sites"], sign)
    angles = np.array(settings["twist_rad"])
    h, ops = hamiltonian(lattice, angles, True)
    energy, frame = np.linalg.eigh(h)
    m, n = np.tril_indices(len(energy), -1)
    gap = energy[m] - energy[n]
    x, y = [(frame.conj().T @ op @ frame)[m,n] for op in ops]
    amp_plus, amp_minus = abs(x+1j*y)**2, abs(x-1j*y)**2
    fd = settings["finite_difference_rad"]
    projector_slopes = []
    for vector, op in zip(np.eye(2), ops):
        h_plus, h_minus = [hamiltonian(lattice, angles+s*fd*vector) for s in (1,-1)]
        assert np.linalg.norm((h_plus-h_minus)/(2*fd)-op) < 4e-7 * np.linalg.norm(op)
        projector_slopes.append((ground_projector(h_plus)-ground_projector(h_minus))/(2*fd))
    px, py = projector_slopes
    curvature_fd = (2/3)*np.trace(ground_projector(h)@px@py).imag
    output = {"ground_gap_MHz": float((energy[3]-energy[2])*5000),
              "projector_curvature": float(curvature_fd), "preparations": {}}
    for prep in settings["initial_states"]:
        p = np.zeros_like(energy)
        if prep == "triplet":
            p[:3] = 1/3
        else:
            temperature_unit = settings["h_over_kB_K_GHz"] * settings["interaction_over_h_GHz"]
            p = np.exp(-(energy-energy[0])*temperature_unit/prep)
            p /= p.sum()
        balance = p[n]-p[m]
        bands = []
        for lo, hi in zip(settings["band_edges_in_V"], settings["band_edges_in_V"][1:]):
            use = (gap >= lo) & (gap < hi)
            weights = balance[use]/(2*gap[use]**2)
            plus, minus = [float(np.sum(weights*a[use])) for a in (amp_plus, amp_minus)]
            bands.append({"plus": plus, "minus": minus, "signed_difference": minus-plus})
        pulses = []
        duration = settings["pulse_duration_in_h_over_V"]
        for tone in settings["pulse_tone_over_V"]:
            upper, lower = taper(gap+tone, duration), taper(gap-tone, duration)
            ix, iy = (upper+lower)/2, (upper-lower)/(2j)
            pulse = {}
            for orientation, name in ((1, "plus_work_over_V_a2"), (-1, "minus_work_over_V_a2")):
                prob = (2*np.pi)**2 * abs(x*ix+orientation*y*iy)**2
                work = float(np.sum(gap*balance*prob))
                assert work >= -1e-12
                pulse[name] = work
                label = "plus" if orientation == 1 else "minus"
                a2 = settings["pulse_twist_amplitude_rad"]**2
                high = (gap >= 190) & (gap < 205)
                pulse[label+"_upperband_up_probability_at_a2"] = float(a2*np.sum(p[n[high]]*prob[high]))
                pulse[label+"_work_second_moment_over_V2_at_a2"] = float(a2*np.sum(gap**2*(p[n]+p[m])*prob))
            contrast = a2*(pulse["minus_work_over_V_a2"] - pulse["plus_work_over_V_a2"])
            second = sum(pulse[key+"_work_second_moment_over_V2_at_a2"] for key in ("plus","minus"))
            pulse["ideal_repetitions_per_hand_for_5_standard_errors"] = float(25*second/contrast**2)
            pulses.append(pulse)
        output["preparations"][str(prep)] = {"ground_weight": float(p[:3].sum()),
                                             "bands": bands, "pulses": pulses}
    total = sum(b["signed_difference"] for b in output["preparations"]["triplet"]["bands"])
    assert abs(total-curvature_fd) < 2e-5
    return output


def compare(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(compare(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(compare(a,b) for a,b in zip(actual, expected))
    return math.isclose(actual, expected, rel_tol=2e-6, abs_tol=2e-8)


def run():
    results = {str(s): compute_one(s) for s in settings["flux_signs"]}
    for prep, entry in results["1"]["preparations"].items():
        other = results["-1"]["preparations"][prep]
        for a, b in zip(entry["bands"], other["bands"]):
            assert compare(a["plus"], b["minus"])
            assert compare(a["minus"], b["plus"])
        for a, b in zip(entry["pulses"], other["pulses"]):
            assert compare(a["plus_work_over_V_a2"], b["minus_work_over_V_a2"])
            assert compare(a["minus_work_over_V_a2"], b["plus_work_over_V_a2"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert compare(results, json.loads(path.read_text(encoding="utf-8")))
        print("3784 independent spectral and source-work checks passed")
    else:
        path.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
