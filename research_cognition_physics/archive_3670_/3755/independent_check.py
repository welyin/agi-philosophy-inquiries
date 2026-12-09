"""Time-resolved endpoint counts on a gauge-dressed charge bridge, in the dark-point limit."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def modes(device, impedance, add_loop):
    side = device["cells_per_axis"]
    end = np.array([1, 0, 0])
    ey, ez = np.eye(3, dtype=int)[1:]
    edges = [(np.zeros(3), 0, 1)]
    if add_loop:
        edges += [(end, 1, 1), (end + ey, 2, 1), (end + ez, 1, -1), (end, 2, -1)]
    groups = {}
    first_moment = 0.0
    for idx in itertools.product(range(side), repeat=3):
        if not any(idx):
            continue
        k = 2 * np.pi * np.array(idx) / side
        d = 2 * np.sin(k / 2)
        curl = np.cross(d, np.eye(3)).T
        stiffness = curl.T @ np.diag(1 + device["lambda"] * d*d) @ curl
        mu, pol = np.linalg.eigh(stiffness)
        path = np.zeros(3, dtype=complex)
        for position, axis, sign in edges:
            path[axis] += sign * np.exp(-1j * (k @ position + k[axis]/2))
        projection = pol[:, 1:].T @ path
        for eigen, amp in zip(mu[1:], projection):
            frequency = device["f0_Hz"] * math.sqrt(eigen)
            weight = impedance * abs(amp)**2 / (2 * side**3 * math.sqrt(eigen))
            # Rotational copies and degenerate eigenvectors contribute a single spectral line.
            key = round(frequency, 3)
            groups[key] = groups.get(key, 0.0) + weight
            first_moment += frequency * weight
    freq = np.array(sorted(groups))
    weights = np.array([groups[key] for key in freq])
    # Divergence-free elementary circulation is transverse and orthogonal to the direct x-link.
    trans = 1 - (side**3-1)/(3*side**3) - 1/side**3 + (4 if add_loop else 0)
    np.testing.assert_allclose(first_moment, device["f0_Hz"] * impedance * trans/2, rtol=2e-12)
    return freq, weights


def kernel(t, freq, weights, coth, detuning, rms):
    def integrand(u):
        phase = 2*np.pi*t*u[:, None]*freq
        log_abs = (np.cos(phase)-1) @ (weights*coth)
        angle = 2*np.pi*t*u*detuning + np.sin(phase) @ weights
        return 2*(1-u)*np.exp(log_abs)*np.cos(angle)

    nodes, quadrature = np.polynomial.legendre.leggauss(72)
    approx = float(quadrature @ integrand((nodes+1)/2)/2)
    panels = 4096
    midpoint = float(integrand((np.arange(panels)+0.5)/panels).mean())
    b = 2*np.pi*rms*t
    error = (4*b + 2*b*b)/(24*panels**2)
    # This certificate also bounds the returned Gaussian quadrature against the integral.
    radius = error + abs(approx-midpoint) + 5e-12
    assert abs(approx-midpoint) < error+5e-12
    assert 0 <= approx <= 1 and 1-approx <= b*b/12+radius
    return {"K":approx, "absolute_quadrature_radius":radius, "short_time_loss_bound":b*b/12}


def odd_remainder_probability(omega_t):
    rem = math.sinh(omega_t)-omega_t
    return 2*omega_t*rem + rem*rem


def calculate():
    cfg = read(HERE/"independent_inputs.json")
    dev = read(HERE/cfg["previous_geometry"])
    charged = read(HERE/cfg["previous_charge"])
    z = cfg["relative_impedance"]
    assert z in charged["z_examples"]
    h, kb = dev["Planck_Js"], dev["Boltzmann_J_per_K"]
    detuning = cfg["endpoint_gap_Hz"]
    times = np.array(cfg["pulse_times_ps"]) * 1e-12
    x = cfg["strain_example"]
    base = cfg["slope_examples_Hz"][0]
    out = {}
    for name, extra in [("direct",False),("with_yz_loop",True)]:
        f, lam = modes(dev,z,extra)
        rows = {}
        for temp in cfg["cold_hot_kelvin"]:
            coth = 1/np.tanh(h*f/(2*kb*temp))
            mean = detuning + float(f @ lam)
            rms = math.sqrt(mean*mean + float(f**2 @ (lam*coth)))
            rows[str(temp)] = {
                "signed_mean_frequency_Hz":mean, "rms_frequency_Hz":rms,
                "windows":[kernel(t,f,lam,coth,detuning,rms) for t in times]}
        out[name] = rows
    # Allow the competing bridge to recalibrate its bare slope using only cold 125 ps counts.
    cold = str(cfg["cold_hot_kelvin"][0])
    gains = {"direct":base, "with_yz_loop": base*math.sqrt(
        out["direct"][cold]["windows"][1]["K"]/out["with_yz_loop"][cold]["windows"][1]["K"])}
    for name, rows in out.items():
        for row in rows.values():
            for t, win in zip(times,row["windows"]):
                omega_t = 2*np.pi*gains[name]*x*t
                win["P_leading_at_example_strain"] = omega_t**2*win["K"]
                win["finite_gate_and_quadrature_absolute_error_frozen_diagonal"] = (
                    odd_remainder_probability(omega_t) + omega_t**2*win["absolute_quadrature_radius"])
    estimates = {}
    for temp in cfg["cold_hot_kelvin"]:
        a,b = [out[key][str(temp)]["windows"][-1] for key in gains]
        floor = sorted([(v["P_leading_at_example_strain"],v["finite_gate_and_quadrature_absolute_error_frozen_diagonal"]) for v in (a,b)])
        (low,el),(hi,eh) = floor
        gap = hi-eh-low-el
        assert gap>0
        alpha = cfg["target_false_decision"]
        # One held-out binomial proportion and exact registered calibration, threshold midway.
        upper_prob = hi+eh
        shots = math.ceil(4*upper_prob/(alpha*gap**2))
        estimates[str(temp)] = {"separation_after_registered_theory_error":gap,
             "largest_guaranteed_per_shot_mean":upper_prob,
             "trials_sufficient_per_fixed_holdout_Chebyshev":shots}
    return {"strain":x,"times_ps":cfg["pulse_times_ps"],"slope_Hz_after_cold_calibration":gains,
            "response":out,"conditional_counting_design":estimates}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=4e-8,atol=4e-15)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,read(HERE/"independent_results.json"))
        print("3755 endpoint-time holdouts, moment bound and finite-gate budget passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
