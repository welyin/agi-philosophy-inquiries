"""Adiabatic two-resonance Fermi pump. All reported work/heat uses hbar*Omega."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def dag(m):
    return m.conj().swapaxes(-1, -2)


def diagonals(m):
    return np.diagonal(m, axis1=-2, axis2=-1).real


def experiment(base, inp, radius, orientation=1, transpose=False, mirror=False, one_drive=False):
    stages = inp["phase_points"]
    theta = 2 * np.pi * np.arange(stages) / stages
    centers = np.array(base["offsets"]) - inp["fermi_frequency_z"]
    if mirror:
        centers[1] *= -1
    b = 0.0 if one_drive else orientation * radius
    d = [centers[0] + radius*np.cos(theta), centers[1] + b*np.sin(theta)]
    dprime = [-radius*np.sin(theta), b*np.cos(theta)]
    angle = np.pi * base["bright_angle_over_pi"]
    vectors = [np.array([1, 0]), np.array([np.cos(angle), np.sin(angle)])]
    matrices, derivs = [], []
    for gamma, delta, velocity, bright in zip(base["linewidths"], d, dprime, vectors):
        proj = np.outer(bright, bright)
        r = (-delta - 0.5j*gamma) / (-delta + 0.5j*gamma)
        phi_dot = -gamma*velocity / (delta**2 + (gamma/2)**2)
        matrices.append(np.eye(2) + (r-1)[:, None, None]*proj)
        derivs.append((1j*r*phi_dot)[:, None, None]*proj)
    s = matrices[1] @ matrices[0]
    derivative = derivs[1] @ matrices[0] + matrices[1] @ derivs[0]
    if transpose:
        s = s.swapaxes(-1, -2)
        derivative = derivative.swapaxes(-1, -2)
    assert np.max(abs(s @ dag(s) - np.eye(2))) < 1e-13
    pump = diagonals(-1j * derivative @ dag(s)).mean(axis=0)
    work = diagonals(-1j * dag(s) @ derivative).mean(axis=0)
    heat = 0.5 * diagonals(derivative @ dag(derivative)).mean(axis=0)
    transmission = np.mean(abs(s[:, 1, 0])**2)
    # S(theta)=sum S_n exp(-i n theta). Positive harmonics raise output energies.
    n = np.fft.fftfreq(stages)*stages
    harmonics = np.fft.ifft(s, axis=0)
    weights = diagonals(harmonics @ dag(harmonics))
    electrons = np.maximum(n, 0) @ weights
    holes = np.maximum(-n, 0) @ weights
    assert np.allclose(holes - electrons, pump, atol=1e-12, rtol=0)
    assert np.allclose((n**2/2) @ weights, heat, atol=1e-12, rtol=0)
    # Incoming equilibrium projector; trace f M (1-f) M, per cycle, long-train limit.
    m = dag(s) @ np.diag([1, 0]) @ s
    coeff = np.fft.ifft(m, axis=0)
    noise = np.maximum(n, 0) @ (abs(coeff)**2).sum(axis=(1, 2))
    assert abs(pump.sum()) < 1e-12 and abs(work.sum()) < 1e-12
    assert np.all(heat + 1e-13 >= (electrons + holes)/2)
    return {"charge_e": pump.tolist(), "work_weights_for_mu": work.tolist(),
            "heat_hbar_omega": heat.tolist(), "electrons": electrons.tolist(),
            "holes": holes.tolist(), "excess_charge_variance_e2_in_lead1": noise,
            "mean_transmission": transmission}


def calculate(inp, base):
    assert base["bright_angle_over_pi"] == 0.25
    z = inp["fermi_frequency_z"]
    det = z - np.array(base["offsets"])
    gamma = np.array(base["linewidths"])
    w = gamma/(det**2 + (gamma/2)**2)
    r = (det - 1j*gamma/2)/(det + 1j*gamma/2)
    curvature = 0.5*w[0]*w[1]*r[1].imag
    circles = {}
    for a in inp["radii"]:
        run = experiment(base, inp, a)
        run["small_area_charge_1"] = curvature*a*a/2
        circles[str(a)] = run
    radius = inp["holdout_radius"]
    forward = circles[str(radius)]
    reverse = experiment(base, inp, radius, orientation=-1)
    flipped = experiment(base, inp, radius, transpose=True)
    mirror = experiment(base, inp, radius, mirror=True)
    one = experiment(base, inp, radius, one_drive=True)
    assert np.allclose(forward["charge_e"], flipped["work_weights_for_mu"], atol=1e-13)
    assert np.allclose(forward["work_weights_for_mu"], flipped["charge_e"], atol=1e-13)
    assert np.max(abs(np.array(forward["work_weights_for_mu"]))) < 1e-13
    assert abs(forward["charge_e"][0]+reverse["charge_e"][0]) < 1e-13
    assert abs(forward["charge_e"][0]+mirror["charge_e"][0]) < 1e-13
    assert abs(one["charge_e"][0]) < 1e-13
    assert np.allclose(reverse["heat_hbar_omega"], forward["heat_hbar_omega"])
    assert np.isclose(sum(flipped["heat_hbar_omega"]), sum(forward["heat_hbar_omega"]))
    assert np.isclose(reverse["excess_charge_variance_e2_in_lead1"],
                      forward["excess_charge_variance_e2_in_lead1"])
    beta = inp["bias_in_hbar_Omega_for_conductance_example"]
    t = forward["mean_transmission"]
    return {"round":3245, "center_curvature":curvature, "forward_circles":circles,
            "reversed_protocol":reverse, "transposed_hardware":flipped,
            "mirrored_second_resonance":mirror, "single_drive":one,
            "linear_bias_example":{"delta_mu_over_hbar_omega":beta,
                "quasistatic_bias_electrons_1_to_2":t*beta,
                "quasistatic_joule_heat_over_hbar_omega":t*beta**2,
                "transposed_bias_work_over_hbar_omega":beta*flipped["work_weights_for_mu"][0]}}


def stable(x):
    if isinstance(x, dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x, list):
        return [stable(v) for v in x]
    if isinstance(x, (float,np.floating)):
        return 0.0 if abs(x) < 1e-13 else float(format(x, ".10g"))
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    base = json.loads((HERE/inp["parent"]).read_text(encoding="utf8"))
    result = stable(calculate(inp, base))
    file = HERE/"results.json"
    if args.check:
        assert result == json.loads(file.read_text(encoding="utf8"))
        print("3245 OK")
    else:
        file.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
