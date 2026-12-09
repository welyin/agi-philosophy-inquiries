"""Predict Trotzky et al.'s 87Rb exchange clocks from optical and collision inputs."""
import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = np.pi
H = 6.62607015e-34
MASS = 86.90918053 * 1.66053906892e-27
LAMBDA = 765e-9
WAVE_RATIO = 765/840
RECOIL_HZ = H/(2*MASS*LAMBDA**2)
A_B = 5.29177210544e-11
A_PAIR = A_B*(2*101.8+100.4)/3


@lru_cache(maxsize=None)
def orbitals(short, long, transverse, cutoff, nq):
    """Symmetry-adapted Wannier functions from real Bloch Hamiltonians."""
    index = np.arange(-cutoff, cutoff+1)
    cellsamples = 8*(cutoff+1)
    length = nq*cellsamples
    nbands = 1 if transverse else 2
    coeff = np.zeros((nbands, length), complex)
    energies = []
    for qindex in range(-(nq//2), nq-nq//2):
        k = index+qindex/nq
        if transverse:
            diagonal = 4*WAVE_RATIO**2*k**2
            terms = ((1, -transverse/4),)
            trials = [np.exp(-.05*k*k)]
        else:
            diagonal = k*k
            terms = ((1, -long/4), (2, short/4))
            x0 = np.arccos(long/(4*short))
            trials = [np.cos(k*x0)*np.exp(-.05*k*k), 1j*np.sin(k*x0)*np.exp(-.05*k*k)]
        h = np.diag(diagonal)
        for step, value in terms:
            band = np.full(len(index)-step, value)
            h += np.diag(band, step)+np.diag(band, -step)
        eig, v = np.linalg.eigh(h)
        energies.append(eig[:nbands])
        for n in range(nbands):
            phase = np.vdot(v[:, n], trials[n])
            assert abs(phase) > .05
            coeff[n, (index*nq+qindex) % length] = v[:, n]*(phase/abs(phase))
    cell_length = PI if transverse else 2*PI
    states = np.fft.ifft(coeff, axis=1)*length/(nq*np.sqrt(cell_length))
    assert np.max(abs(states.imag)) < 1.e-9
    dx = cell_length/cellsamples
    assert np.allclose(states.real@states.real.T*dx, np.eye(nbands))
    return states.real, dx, np.asarray(energies)


def exchange(short, long, trans, cutoff=16, nq=8):
    wx, dx, bands = orbitals(short, long, 0, cutoff, nq)
    wy, dy, _ = orbitals(0, 0, trans, cutoff, nq)
    left, right = (wx[0]+wx[1])/np.sqrt(2), (wx[0]-wx[1])/np.sqrt(2)
    # g3D=4 pi hbar^2 a/M; units k_short, k_trans, k_trans in the three axes.
    pref = 8*PI*A_PAIR*(2*PI/LAMBDA)*WAVE_RATIO**2*(np.sum(wy[0]**4)*dy)**2
    onsite = pref*np.sum(left**4)*dx
    inter = pref*np.sum(left**2*right**2)*dx
    delta_j = -pref*np.sum(left**3*right)*dx
    j = np.mean(bands[:, 1]-bands[:, 0])/2
    jp = j+delta_j
    block = np.array([[2*inter, -2*jp], [-2*jp, onsite+inter]])
    vals, vecs = np.linalg.eigh(block)
    assert vals[0] < 0
    ideal = (np.hypot(onsite, 4*j)-onsite)/2
    return {"tunnel_Hz": j*RECOIL_HZ, "U_Hz": onsite*RECOIL_HZ,
            "interaction_assisted_hop_Hz": delta_j*RECOIL_HZ,
            "direct_intersite_Hz": inter*RECOIL_HZ,
            "singleband_exchange_Hz": ideal*RECOIL_HZ,
            "extended_exchange_Hz": -vals[0]*RECOIL_HZ,
            "extended_high_line_Hz": vals[1]*RECOIL_HZ,
            "low_mode_doublon_weight": vecs[1, 0]**2,
            "J_over_U": j/onsite}


def tilted(base, bias):
    u = base["U_Hz"]
    t = base["tunnel_Hz"] + base["interaction_assisted_hop_Hz"]
    v = base["direct_intersite_Hz"]
    # triplet and even/odd doublons, odd energy U-V; singlet reference zero.
    mat = np.array([[2*v, -2*t, 0.], [-2*t, u+v, bias*u], [0., bias*u, u-v]])
    eig, states = np.linalg.eigh(mat)
    peak = np.argmax(states[0, :]**2)
    return {"tilt_over_U": bias, "dominant_signed_rate_Hz": -eig[peak],
            "ratio_to_symmetric": -eig[peak]/base["extended_exchange_Hz"],
            "triplet_probability": states[0, peak]**2}


def calculate():
    # Supplemental S1: optical band-structure approximations, not spin-frequency inputs.
    deep, shallow = exchange(20., 10., 41.), exchange(15., 10., 41.)
    calib = [exchange(20*(1+a*.02), 10*(1+b*.02), 41*(1+c*.02))["extended_exchange_Hz"]
             for a, b, c in itertools.product((-1, 1), repeat=3)]
    fine = exchange(20., 10., 41., 22, 16)
    assert abs(fine["extended_exchange_Hz"]-deep["extended_exchange_Hz"]) < 1.e-7
    observed = 4.8
    ratio = shallow["extended_exchange_Hz"]/deep["extended_exchange_Hz"]
    square_ratio = (shallow["tunnel_Hz"]/deep["tunnel_Hz"])**2
    quarter_from_deep = 250/(observed*ratio)
    pfast = shallow["low_mode_doublon_weight"]
    relative_node_width = (2/PI)*np.arcsin(pfast/(1-pfast))
    result = {"source": "https://arxiv.org/pdf/0712.1853", "scattering": "https://doi.org/10.1103/PhysRevLett.88.093201",
              "recoil_Hz": RECOIL_HZ, "elastic_scattering_length_Bohr": A_PAIR/A_B,
              "20Er": deep, "15Er": shallow, "20Er_observed_slow_line_Hz": [observed, .4],
              "20Er_predicted_minus_observed_over_observed": (deep["extended_exchange_Hz"]-observed)/observed,
              "20Er_corner_range_Hz": [min(calib), max(calib)],
              "20Er_table_parameter_exponential_approx_Hz": 2*(15.24-.36)*RECOIL_HZ*np.exp(-10),
              "20Er_window_recoil_coordinate_only_Hz": [2*(15.24-.36)*RECOIL_HZ*np.exp(-d/2) for d in (20.4,19.6)],
              "numerical_check_20Er_cutoff22_q16_Hz": fine["extended_exchange_Hz"],
              "15Er_zero_bias_quarter_period_ms": 250/shallow["extended_exchange_Hz"],
              "using_only_measured_deep_rate_as_scale": {
                  "extended_rate_ratio": ratio, "square_bare_tunnel_ratio": square_ratio,
                  "predicted_15Er_rate_Hz_and_error_from_20Er_rate_only": [observed*ratio, .4*ratio],
                  "conditional_15Er_quarter_ms": quarter_from_deep,
                  "ideal_unresolved_fast_line_relative_node_bound": relative_node_width,
                  "range_ms_deep_rate_only": [250/(5.2*ratio), 250/(4.4*ratio)],
                  "quoted_first_15Er_node_ms": 4.5,
                  "fractional_difference_from_reported_node": quarter_from_deep/4.5-1},
              "15Er_three_biases": [tilted(shallow, d) for d in (0., 1.32, 1.70)]}
    return result


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(val) for k, val in v.items()}
    if isinstance(v, list):
        return [rounded(val) for val in v]
    return round(float(v), 8) if isinstance(v, (float, np.floating)) else v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = rounded(calculate())
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("3252 independent results differ")
        print("3252 independent checks passed")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
