import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def cubic(length, J, U, speed, edges, duration):
    momenta = 2 * np.pi * np.fft.fftfreq(length)
    k = np.stack(np.meshgrid(momenta, momenta, momenta, indexing="ij"), -1).reshape(-1, 3)[1:]
    khat = 2 * np.sin(k / 2)
    norm2 = np.sum(khat**2, axis=1)
    omega = speed * np.sqrt(norm2)
    projector = np.eye(3) - khat[:, :, None] * khat[:, None, :] / norm2[:, None, None]
    count = length**3
    variance = U / (2 * count) * (projector.diagonal(axis1=1, axis2=2) / omega[:, None]).sum(axis=0)
    coulomb = U / (2 * count) * np.sum(1 / norm2)
    gap = omega + J * norm2
    weight = (2*J)**2 * U * projector[:, 0, 0] * np.cos(k[:, 0]/2)**2 / (2 * count * omega)
    spectral = 2 * weight / gap
    def energy_coefficient(twist):
        p = np.array([twist, 0., 0.])
        vertex = np.sin(p - k/2)
        # Project before taking the norm to suppress cancellation at the origin.
        transverse = np.einsum("kij,kj->ki", projector, vertex)
        gaps = omega + 2*J*np.sum(np.cos(p) - np.cos(p-k), axis=1)
        assert np.min(gaps) > 0
        virtual = (2*J)**2*U/(2*count) * np.sum(np.sum(transverse**2, axis=1)/(omega*gaps))
        return coulomb + J*np.dot(variance, np.cos(p)) - virtual

    h = 0.0004
    second = (energy_coefficient(h)+energy_coefficient(-h)-2*energy_coefficient(0))/h**2
    shift = -J*variance[0] - spectral.sum()
    np.testing.assert_allclose(second, shift, rtol=2e-6)
    bins = np.histogram(gap, bins=edges, weights=spectral)[0]
    np.testing.assert_allclose(bins.sum(), spectral.sum())
    return dict(length=length, coulomb_q2=coulomb, link_variance=variance[0],
                rest_q2=energy_coefficient(0.), bare_curvature=2*J, curvature_q2=shift,
                diamagnetic_q2=-J*variance[0], regular_static_by_band=bins.tolist(),
                finite_difference_curvature_q2=second, first_spectral_gap=float(np.min(gap)),
                return_pulse_work_per_q2_twist2=float(np.sum(4*weight*np.sin(gap*duration/2)**2/gap)))

def compute(spec):
    spacing = json.loads((HERE/spec["spacing_source"]).read_bytes())["selected_spacing_in_s"]
    speed = spacing * np.exp((1-spacing**2)/2)
    return dict(speed=speed, boxes=[cubic(n,spec["hopping"],spec["electric_stiffness"],speed,
                                          spec["band_edges"],spec["pulse_duration"]) for n in spec["boxes"]])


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
