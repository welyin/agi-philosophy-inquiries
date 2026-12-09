import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def area_matrix(b):
    x, y, z = b
    return np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])


def recipient_amplitudes(metric, magnetic):
    gram = metric + 1j * area_matrix(magnetic)
    values, vectors = np.linalg.eigh(gram)
    assert values.min() > -1e-12
    keep = values > 1e-10
    channels = np.sqrt(values[keep, None]) * vectors[:, keep].conj().T
    np.testing.assert_allclose(channels.conj().T @ channels, gram, atol=2e-14)
    return channels


def lattice(side, flux):
    sites = list(np.ndindex(side, side, side))
    indices = {site: i for i, site in enumerate(sites)}
    momenta = []
    for axis in range(3):
        shift = np.zeros((len(sites), len(sites)), complex)
        for row, site in enumerate(sites):
            target = list(site)
            target[axis] += 1
            if tuple(target) in indices:
                phase = flux * site[0] if axis == 1 else 0.0
                shift[row, indices[tuple(target)]] = np.exp(1j * phase)
        momenta.append((shift - shift.conj().T) / (2j))
    return momenta, indices


def pulse(channels, momenta, state, times):
    transfer = np.vstack([sum(v * p for v, p in zip(channel, momenta))
                          for channel in channels])
    second = transfer.conj().T @ transfer
    count = len(state)
    empty = np.zeros((len(transfer), len(transfer)), complex)
    generator = np.block([[np.zeros_like(second), transfer.conj().T],
                          [transfer, empty]])
    energies, modes = np.linalg.eigh(generator)
    population, paths = np.linalg.eigh(second)
    profile = abs(paths.conj().T @ state)**2
    incoming = np.r_[state, np.zeros(len(transfer))]
    weights = modes.conj().T @ incoming
    second_moment = np.vdot(state, second @ state).real
    fourth_moment = np.linalg.norm(second @ state)**2
    probabilities = []
    for t in times:
        outgoing = modes @ (np.exp(-1j * t * energies) * weights)
        arrived = np.linalg.norm(outgoing[count:])**2
        predicted = profile @ np.sin(t * np.sqrt(np.maximum(population, 0)))**2
        np.testing.assert_allclose(arrived, predicted, atol=2e-13)
        assert -1e-13 <= t*t*second_moment - arrived <= t**4*fourth_moment/3 + 1e-13
        probabilities.append(arrived)
    return second, second_moment, fourth_moment, np.array(probabilities)


def compute(cfg):
    metric = np.diag(cfg["real_metric"])
    diagonal = np.diag(metric)
    target = np.sqrt(np.linalg.det(metric) / diagonal)
    bx, by = cfg["first_two_normalized_quadratures"]
    third = np.sqrt(1 - bx*bx - by*by)
    phi = cfg["plaquette_flux"]
    times = np.asarray(cfg["windows"])
    rows = []
    common_flat = None
    for normalized_z in (third, -third, 0.0):
        b = target * [bx, by, normalized_z]
        channels = recipient_amplitudes(metric, b)
        gram = channels.conj().T @ channels
        np.testing.assert_allclose(np.linalg.det(gram),
                                   np.linalg.det(metric) - b @ metric @ b, atol=2e-13)
        np.testing.assert_allclose(gram.real, metric, atol=2e-14)
        assert len(channels) == (3 if normalized_z == 0 else 2)
        values = []
        for field in (0., phi, -phi):
            momenta, sites = lattice(cfg["side"], field)
            initial = np.zeros(len(sites), complex)
            for site in cfg["incoming_pair"]:
                initial[sites[tuple(site)]] = 1/np.sqrt(2)
            second, m2, m4, probabilities = pulse(channels, momenta, initial, times)
            analytic = sum(gram[i,j]*momenta[i] @ momenta[j]
                           for i in range(3) for j in range(3))
            np.testing.assert_allclose(analytic, second, atol=1e-13)
            if field == 0:
                if common_flat is None:
                    common_flat = second
                np.testing.assert_allclose(second, common_flat, atol=1e-12)
            else:
                values.append((m2, m4, probabilities))
        pos, neg = values
        difference = pos[0] - neg[0]
        np.testing.assert_allclose(difference, b[2]*np.sin(phi)/2, atol=2e-13)
        bound = times**4*(pos[1]+neg[1])/3
        odd = pos[2] - neg[2]
        assert np.all(abs(odd-times**2*difference) <= bound+1e-12)
        if normalized_z != 0:
            assert bound[0] < abs(times[0]**2*difference)
        else:
            np.testing.assert_allclose(odd, 0, atol=2e-13)
        rows.append(dict(ports=len(channels), magnetic=b.tolist(),
                         zero_field_second_moment=np.vdot(initial,common_flat@initial).real,
                         held_out_signed_second_moment=difference,
                         positive_flux_arrival=pos[2].tolist(), negative_flux_arrival=neg[2].tolist(),
                         odd_window_probability=odd.tolist(), short_time_bound=bound[0]))
    return dict(samples=rows)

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
