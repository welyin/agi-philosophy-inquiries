import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    size = cfg["sites"]
    winding = cfg["winding"]
    assert winding % 2 == 0
    r = cfg["onsite_strength"]
    time = cfg["readout_time"]
    delta = 2 * np.pi * winding / size
    eye = np.eye(4)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    beta = np.kron(z, np.eye(2))
    ax, ay = np.kron(x, x), np.kron(x, y)
    rotation = ay @ beta
    sector = -1j * ax @ rotation
    flip = np.kron(np.eye(2), x)
    angles = delta * np.arange(size)
    frames = [np.cos(a/2)*eye + np.sin(a/2)*rotation for a in angles]
    blocks = [frame @ beta @ frame.conj().T for frame in frames]
    calibration = []
    for block in blocks:
        probes = []
        for ref in (beta, ay):
            bright = (block + ref) / 2
            probabilities = np.linalg.eigvalsh(bright.conj().T @ bright)
            np.testing.assert_allclose(probabilities, probabilities[0], atol=1e-13)
            probes.append(2 * probabilities[0] - 1)
        calibration.append(probes)
    readings = np.array(calibration)
    phasors = readings[:, 0] + 1j * readings[:, 1]
    inferred_step = np.angle(np.roll(phasors, -1) * phasors.conj())
    np.testing.assert_allclose(inferred_step, delta, atol=1e-13)
    step = inferred_step[0]
    comparison = []
    for tracked in (False, True):
        H = np.zeros((4*size, 4*size), dtype=complex)
        D = np.zeros_like(H)
        for j, frame in enumerate(frames):
            neighbor = (j + 1) % size
            src = slice(4*j, 4*j + 4)
            dst = slice(4*neighbor, 4*neighbor + 4)
            H[src, src] = r * blocks[j]
            D[src, src] = frame @ flip @ frame.conj().T
            bond = frame @ ax @ frames[neighbor].conj().T if tracked else ax
            H[src, dst] = bond / (2j)
            H[dst, src] = H[src, dst].conj().T
        eigenvalues, eigenvectors = np.linalg.eigh(H)
        records, predicted_spectrum = [], []
        for mode in range(size):
            k = 2*np.pi*mode/size
            hopping = np.sin(k) * (1 if tracked else np.cos(step/2))
            splitting = 0 if tracked else 2*np.sin(step/2)*np.cos(k)
            energy = np.hypot(r, hopping)
            predicted_spectrum.extend(sign*energy + spin*splitting/2
                                      for sign in (1,-1) for spin in (1,-1))
            if mode not in cfg["test_modes"]:
                continue
            upper = (eye + (r*beta + hopping*ax)/energy)/2
            projector = upper @ ((eye + sector)/2)
            _, vectors = np.linalg.eigh(projector)
            plus = vectors[:, -1]
            minus = flip @ plus
            def lab_mode(internal):
                return np.concatenate([np.exp(1j*k*j)*frame@internal
                                       for j, frame in enumerate(frames)]) / np.sqrt(size)
            # Identical preparation for both bond prescriptions, independent of their bands.
            initial_internal = np.array([1, 1, 0, 0], complex) / np.sqrt(2)
            prepared = lab_mode(initial_internal)
            np.testing.assert_allclose(D @ prepared, prepared, atol=1e-13)
            weights = eigenvectors.conj().T @ prepared
            final = eigenvectors @ (np.exp(-1j*eigenvalues*time)*weights)
            measured = np.vdot(final, D @ final).real
            prediction = np.cos(splitting*time)
            np.testing.assert_allclose(measured, prediction, atol=2e-12)
            np.testing.assert_allclose(H@lab_mode(plus), (energy+splitting/2)*lab_mode(plus), atol=2e-13)
            np.testing.assert_allclose(H@lab_mode(minus), (energy-splitting/2)*lab_mode(minus), atol=2e-13)
            records.append(dict(mode=mode, energy_center=energy, spin_gap=splitting,
                                measured_contrast=measured, predicted_contrast=prediction))
        np.testing.assert_allclose(eigenvalues, np.sort(predicted_spectrum), atol=1e-12)
        comparison.append(dict(transport_tracks_frames=int(tracked), readouts=records,
                               spectral_error=float(np.max(np.abs(eigenvalues-np.sort(predicted_spectrum))))))
    return dict(onsite_reference_components=calibration, measured_angular_step=step,
                observation_time=time, compared_transports=comparison)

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
