"""Finite local-stress readouts. Exact square-pulse and time-averaged Gaussian response."""
import argparse
import json
from pathlib import Path

import numpy as np


N = 12
A0 = 0.5
M = 1.0
AMPLITUDE = 0.05
START = 0.3
DURATION = 0.6
WINDOW = 0.4
RECEIVERS = (3, 4)
DELAYS = (2.3, 3.3)
I = np.eye(N)
Z = np.zeros_like(I)
J = np.block([[Z, I], [-I, Z]])
EDGES = I - np.roll(I, -1, axis=0)


def parts(strokes, neighbor):
    d = (np.exp(strokes) + np.roll(np.exp(strokes), 1)) / 2
    effective = ((1 - neighbor) * strokes
                 + neighbor * (np.roll(strokes, 1) + np.roll(strokes, -1)) / 2)
    mass = np.diag(M**2 * d) + EDGES.T @ np.diag(np.exp(-effective)/A0**2) @ EDGES
    return 1 / d, mass


def spectrum_parts(strokes, neighbor):
    kinetic, potential = parts(strokes, neighbor)
    root = np.sqrt(kinetic)
    omega2, vectors = np.linalg.eigh(root[:, None] * potential * root[None, :])
    return np.sqrt(omega2), root[:, None]*vectors, vectors/root[:, None]


def pulse_propagator(stroke, neighbor):
    omega, left, right = spectrum_parts(stroke * I[0], neighbor)
    cosine = np.diag(np.cos(omega * DURATION))
    sine = np.sin(omega * DURATION)
    return np.block([[left @ cosine @ right.T, left @ np.diag(sine/omega) @ left.T],
                     [-right @ np.diag(sine*omega) @ right.T, right @ cosine @ left.T]])


def force(site, neighbor):
    mask = I[site]
    d = (mask + np.roll(mask, 1)) / 2
    weights = (1-neighbor)*mask + neighbor*(np.roll(mask, 1)+np.roll(mask, -1))/2
    potential = EDGES.T @ np.diag(weights/A0**2) @ EDGES - M**2*np.diag(d)
    return np.block([[potential, Z], [Z, np.diag(d)]])


def modal_frame():
    omega, vectors, _ = spectrum_parts(np.zeros(N), 0)
    into = np.block([[np.sqrt(omega)[:, None]*vectors.T, Z],
                     [Z, vectors.T/np.sqrt(omega)[:, None]]])
    # z = C x consists of the + and - free circular coordinates.
    circular = np.block([[I, -1j*I], [I, 1j*I]])/np.sqrt(2)
    return omega, into, np.linalg.inv(into), circular


def free_averaged_force(f, time, width, frequencies, circular):
    # Bilinear expression, not a modulus squared: use the sum of signed frequencies.
    pairs = frequencies[:, None]+frequencies[None, :]
    weights = np.exp(1j*pairs*time)*np.sinc(pairs*width/(2*np.pi))
    circular_form = circular.conj() @ f @ circular.conj().T
    return (circular.T @ (weights*circular_form) @ circular).real


def norm_f(matrix):
    return np.linalg.norm(matrix, 'fro')


def one_model(neighbor):
    omega, into, out, circular = modal_frame()
    frequencies = np.concatenate((omega, -omega))
    v0 = np.eye(2*N)/2
    w0 = v0 + 1j*J/2
    drive = out.T @ force(0, neighbor) @ out
    states = []
    pulse_work = {}
    for sign in (1, -1):
        propagator = into @ pulse_propagator(sign*AMPLITUDE, neighbor) @ out
        assert norm_f(propagator @ J @ propagator.T-J) < 1e-11
        state = propagator @ v0 @ propagator.T
        states.append(state)
        pulse_work[str(sign)] = np.dot(np.tile(omega, 2),np.diag(state-v0))/2
    delta_v = (states[0]-states[1])/2
    max_time_deviation = sum(norm_f(v-v0) for v in states)/2
    results = {}
    for receiver in RECEIVERS:
        read = out.T @ force(receiver, neighbor) @ out
        assert norm_f(read @ J @ drive - drive @ J @ read) < 1e-12
        settings = {}
        for t in DELAYS:
            f_obs = free_averaged_force(read, t-START-DURATION, WINDOW, frequencies, circular)
            signal = np.trace(f_obs @ delta_v)/2
            # Independent weak-limit expression for a rectangular drive and receiver.
            middle = t-START-DURATION/2
            f_twice = free_averaged_force(read,middle,WINDOW,frequencies,circular)
            f_twice = free_averaged_force(f_twice,0.,DURATION,frequencies,circular)
            wightman = np.trace(f_twice @ w0 @ drive @ w0.T)/2
            weak_prediction = -2*AMPLITUDE*DURATION*wightman.imag
            equal = np.trace(read @ w0 @ drive @ w0.T)/2
            # Shot estimate also valid for a randomly sampled time within the window.
            f_norm = norm_f(read)
            wmax = max(omega)
            detuning = (np.exp(.051)-1)*wmax
            gain = np.exp(detuning*(DURATION+1.e-5))
            cov_spread = np.sqrt(2*N)*(gain**2-1)/2
            variance = (f_norm**2*(gain**2/2+.5)**2/2
                        + (f_norm*cov_spread/2)**2 + .0001)
            # Field drift can be bounded in the interaction frame of free evolution.
            derivative_amp = (DURATION+1.e-5)*wmax*np.exp(.051)*gain**2
            derivative_time = detuning*gain**2
            stroke_cov_bound = np.sqrt(2*N)*(derivative_amp*1.e-5+derivative_time*1.e-5)
            force_error = (f_norm*stroke_cov_bound/2
                           + wmax*f_norm*max_time_deviation*0.0001
                           + .00015 + .0003)
            settings[str(t)] = {
                "odd_force_after_pulse":signal,"weak_mean_response":weak_prediction,
                "raw_equal_time_vacuum_connected_force_covariance":equal.real,
                "equal_time_retarded_force_commutator":-2*equal.imag,
                "per_shot_force_variance_upper":variance,
                "bounded_read_interval":[signal-force_error,signal+force_error],
            }
        results[str(receiver)] = settings
    return {"pulse_work":pulse_work, "ports":results}


def calculate():
    result = {str(v):one_model(v) for v in (0,1)}
    sd = .0003
    shots = 10**12
    max_variance = max(abs(v["per_shot_force_variance_upper"])
        for model in result.values() for port in model["ports"].values() for v in port.values())
    # A single unknown candidate is implemented, four reported measurements.
    fail_bound = 4*max_variance /(2*shots*sd**2)
    return {"settings":{"sites":N,"cell_length":A0,"m":M,"amplitude":AMPLITUDE,
        "start":START,"duration":DURATION,"instrument_window":WINDOW,
        "stroke_halfwidth":1.e-5,"duration_halfwidth":1.e-5,"clock_halfwidth":.0001,
        "calibrated_bias_halfwidth":.00015,"sample_halfwidth":sd,
        "shots_per_polarity_per_window":shots},
        "models":result, "four_measurement_statistical_failure_upper": fail_bound}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return round(float(x),12) if isinstance(x,(float,np.floating)) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = rounded(calculate())
    path = Path(__file__).with_name("independent_results.json")
    if args.write:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    elif data != json.loads(path.read_text(encoding="utf-8")):
        raise SystemExit("3032 independent results differ")
    else:
        print("3032 independent local stress and finite-pulse checks OK")
