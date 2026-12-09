"""Direct 50-register interferometry and an exactly closed seven-mode port."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
REFERENCE = json.loads((HERE / CFG["length_source"]).read_text(encoding="utf-8"))["selected_spacing_in_s"]


def geometry(strain):
    x = np.exp(strain)
    lengths = REFERENCE * np.array([x, np.hypot(x / 2, np.sqrt(3) / (2*x)),
                                     np.hypot(x / 2, np.sqrt(3) / (2*x))])
    return lengths * np.exp((1 - lengths**2) / 2)


def physical(q, weights, gain):
    z, w = np.exp(1j*q)
    arrows = [z-1, w-1, w/z-1]
    loops = [[1, -1, z], [-w, z, -z]]
    d = np.sqrt(np.sqrt(2) * CFG["speed_ratio"] * gain)
    u = 1 / weights
    u /= np.linalg.norm(u)
    h = np.zeros((50, 50), dtype=complex)
    face = np.zeros((50, 2), dtype=complex)
    h[1:4, 0] = weights * arrows
    for side, orientation in enumerate(loops):
        s = 4 + 23 * side
        face[s:s+3, side] = u
        for j in range(2):
            h[s+3+j, s+j:s+j+2] = gain * CFG["lock_to_relay_gain"] * weights[j:j+2] * [1, -1]
        for j in range(3):
            for ell in range(3):
                l = s + 5 + 6*j + 2*ell
                h[l, j+1] = d * weights[(ell+1) % 3]
                h[l+1, l] = gain * weights[ell]
                h[s+j, l+1] = -orientation[j] * d * weights[(ell+2) % 3]
    return h + h.conj().T, face


def star(weights, gain):
    d = np.sqrt(np.sqrt(2) * CFG["speed_ratio"] * gain)
    a = d * np.roll(weights, -2)
    b = gain * weights
    h = np.zeros((7, 7))
    h[0, 1::2] = a
    for ell in range(3):
        h[2+2*ell, 1+2*ell] = b[ell]
    return h + h.T, 1 / (1 + np.sum((a/b)**2))


def evolve(energy, vectors, vector, time):
    return vectors @ (np.exp(-1j*time*energy) * (vectors.conj().T @ vector))


def lines(energies, weight):
    positive = []
    for energy, power in zip(energies, weight):
        if energy > 1e-7 and power > 1e-10:
            if positive and abs(energy - positive[-1][0]) < 1e-7:
                positive[-1][1] += power
            else:
                positive.append([energy, power])
    return positive


def uniform_readout(strain, gain):
    w = geometry(strain)
    h, faces = physical(np.zeros(2), w, gain)
    f = faces.sum(axis=1) / np.sqrt(2)
    full_e, full_v = np.linalg.eigh(h)
    spec = abs(full_v.conj().T @ f)**2
    sub, w0 = star(w, gain)
    es, vs = np.linalg.eigh(sub)
    l_full = lines(full_e, spec)
    assert np.allclose(l_full, lines(es, abs(vs[0])**2), atol=4e-12)
    assert abs(spec[abs(full_e)<1e-8].sum() - w0) < 1e-12
    assert abs(w0 + 2*sum(row[1] for row in l_full) - 1) < 1e-12
    timescale = np.pi / (geometry(0)[0] * np.sqrt(gain**2 + 3*np.sqrt(2)*CFG["speed_ratio"]*gain))
    readings = []
    for factor in [1, 2, 5, 10]:
        t = timescale*factor
        state = evolve(full_e, full_v, f, t)
        amplitude = np.vdot(f, state)
        prediction = w0 + sum(2*p*np.cos(e*t) for e, p in l_full)
        assert abs(amplitude - prediction) < 1e-12
        assert np.linalg.norm(state[:4]) < 1e-12
        readings.append([t, amplitude.real, abs(amplitude)**2])
    return {"strain": strain, "relay_gain": gain, "zero_line_probability": w0,
            "positive_lines_energy_and_weight": l_full,
            "rms_energy_about_carrier": np.linalg.norm(h @ f),
            "time_face_amplitude_face_probability": readings}


def local_readout(strain, gain, size):
    weights = geometry(strain)
    t0 = uniform_readout(0, gain)["time_face_amplitude_face_probability"][0][0]
    states = np.zeros((2, size, size, 50), dtype=complex)
    high = 0.
    for i in range(size):
        for j in range(size):
            h, face = physical(2*np.pi*np.array([i,j])/size, weights, gain)
            es, vs = np.linalg.eigh(h)
            initial = face[:, 0]
            overlaps = vs.conj().T @ initial
            high += sum(abs(overlaps[abs(es) > gain*min(weights)/2])**2) / size**2
            for ix, t in enumerate([t0, 1.]):
                states[ix, i, j] = vs @ (np.exp(-1j*t*es) * overlaps)
    probs = abs(np.fft.ifft2(states, axes=(1,2)))**2
    rows = []
    for table in probs:
        roles = table.sum(axis=(0,1))
        assert abs(roles.sum() - 1) < 1e-12
        face = roles[4:7].sum() + roles[27:30].sum()
        locks = roles[7:9].sum() + roles[30:32].sum()
        bridges = roles[9:27].sum() + roles[32:50].sum()
        assert abs(roles[:4].sum() + face + locks + bridges - 1) < 1e-12
        rows.append([roles[0], roles[1:4].sum(), face, locks, bridges, 1-table[0,0].sum()])
    return {"box": [size, size], "strain": strain, "relay_gain": gain,
            "times": [t0, 1.], "high_frequency_threshold": gain*min(weights)/2,
            "weight_above_absolute_threshold": high,
            "node_edge_face_lock_bridge_outside_addressed_cell": rows}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):
        return [clean(v) for v in value]
    return round(float(value), 9) + 0.


def run():
    return clean({"uniform_two_face_port": [uniform_readout(s, g)
                  for s in [0., .2] for g in CFG["relay_gains"]],
                  "single_triangle_port": [local_readout(s, 16, 8) for s in [0., .2]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
        print("3587 independent OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
