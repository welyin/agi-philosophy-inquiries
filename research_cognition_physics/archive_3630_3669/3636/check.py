"""Physical incidence receivers, cyclic reference and a finite open flux cube."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def incidence(amplitudes, phases, extra=0.0):
    matrix = np.zeros((3, 3), complex)
    for i, (amplitude, phase) in enumerate(zip(amplitudes, phases)):
        weight = amplitude * np.exp(1j * phase)
        matrix[i, i] = -weight
        matrix[(i + 1) % 3, i] = weight * np.exp(1j * (extra if i == 0 else 0))
    return matrix


def momenta_and_source(side, axes, flux):
    sites = list(np.ndindex((side,) * 3))
    index = {site: n for n, site in enumerate(sites)}
    head = [0, 0, 0]
    head[axes[0]] = head[axes[1]] = 1
    initial = np.zeros(len(sites))
    initial[[0, index[tuple(head)]]] = 1 / np.sqrt(2)
    currents = []
    for i in range(3):
        shift = np.zeros((len(sites), len(sites)), complex)
        for n, site in enumerate(sites):
            neighbor = list(site)
            neighbor[i] += 1
            if tuple(neighbor) in index:
                phase = flux * site[axes[0]] if i == axes[1] else 0.0
                shift[n, index[tuple(neighbor)]] = np.exp(1j * phase)
        currents.append((shift - shift.conj().T) / (2j))
    return currents, initial


def evolve(transfers, state, times):
    rows, cols = transfers.shape
    h = np.zeros((rows + cols, rows + cols), complex)
    h[cols:, :cols] = transfers
    h[:cols, cols:] = transfers.conj().T
    e, v = np.linalg.eigh(h)
    prepared = np.r_[state, np.zeros(rows)]
    weights = v.conj().T @ prepared
    trajectories = (np.exp(-1j * np.outer(times, e)) * weights) @ v.T
    probabilities = np.sum(abs(trajectories[:, cols:])**2, axis=1)
    np.testing.assert_allclose(np.sum(abs(trajectories)**2, axis=1), 1, atol=2e-12)
    moment2 = np.linalg.norm(transfers @ state)**2
    moment4 = np.linalg.norm(transfers.conj().T @ (transfers @ state))**2
    return trajectories, probabilities, moment2, moment4


def route(matrix, currents):
    return np.vstack([sum(a * current for a, current in zip(row, currents)) for row in matrix])


def physical_paths(cfg, currents):
    """Independent site-basis construction; each physical rotor changes by at most one."""
    count = cfg["reference_sites"]
    advance = np.roll(np.eye(count), 1, axis=0)
    groups = []
    for receiver in range(3):
        links = []
        for i, (amplitude, steps) in enumerate(zip(cfg["axis_amplitudes"], cfg["reference_steps"])):
            sign = int(receiver == (i + 1) % 3) - int(receiver == i)
            links.append(sign * amplitude * np.kron(currents[i], np.linalg.matrix_power(advance, steps)))
        groups.append(sum(links))
    return np.vstack(groups)


def compute(cfg):
    count = cfg["reference_sites"]
    angle = 2 * np.pi * cfg["momentum_sector"] / count
    amplitudes = np.array(cfg["axis_amplitudes"])
    side = cfg["box_side"]
    flux = cfg["external_flux"]
    times = np.array(cfg["times"])
    steps = np.array(cfg["reference_steps"])
    fraction = cfg["marked_positive_sector_weight"]
    V = incidence(amplitudes, steps * angle)
    gram = V.conj().T @ V
    metric = gram.real
    # Reconstruct all quadratures from real arm calibrations and one oriented sign.
    calibrated_j = np.sqrt(np.diag(metric)/2)
    phase_cosines = -metric/np.outer(calibrated_j,calibrated_j)
    np.fill_diagonal(phase_cosines,1)
    sin_xy = -np.sign(gram[0,1].imag)*np.sqrt(1-phase_cosines[0,1]**2)
    sin_xz = (phase_cosines[1,2]-phase_cosines[0,1]*phase_cosines[0,2])/sin_xy
    phase_vectors = np.array([1, phase_cosines[0,1]+1j*sin_xy, phase_cosines[0,2]+1j*sin_xz])
    inferred_gram = -np.outer(calibrated_j*phase_vectors.conj(),calibrated_j*phase_vectors)
    np.fill_diagonal(inferred_gram,2*calibrated_j**2)
    np.testing.assert_allclose(inferred_gram,gram,atol=3e-15)
    correlations = metric/np.sqrt(np.outer(np.diag(metric),np.diag(metric)))
    np.fill_diagonal(correlations,0)
    gram_marked = fraction * gram + (1-fraction) * gram.conj()
    np.testing.assert_allclose(np.linalg.det(gram_marked).real, 4*fraction*(1-fraction)*np.linalg.det(metric))
    dark = np.ones(3)/np.sqrt(3)
    np.testing.assert_allclose(dark @ V, 0, atol=1e-15)
    new_angle = cfg["endpoint_extra_steps"] * angle
    lifted = incidence(amplitudes, steps * angle, extra=new_angle)
    lifted_squared = np.linalg.eigvalsh(lifted.conj().T @ lifted)
    lift_det = 4*np.prod(amplitudes**2)*np.sin(new_angle/2)**2
    np.testing.assert_allclose(lifted_squared.prod(), lift_det)

    planes = {}
    for i, j in itertools.combinations(range(3), 2):
        rows = []
        for field in (flux, -flux):
            currents, initial = momenta_and_source(side, (i,j), field)
            rows.append(evolve(route(V, currents), initial, times))
        plus, minus = rows
        exact = gram[i,j].imag * np.sin(flux) / 2
        np.testing.assert_allclose(plus[2] - minus[2], exact, atol=1e-13)
        odd = plus[1] - minus[1]
        bound = (plus[3] + minus[3]) * times[0]**4 / 3
        assert abs(odd[0] - times[0]**2 * exact) <= bound < abs(times[0]**2 * exact)
        mirror = evolve(route(V.conj(), currents), initial, times)
        np.testing.assert_allclose(mirror[1], plus[1], atol=1e-12)
        planes["xyz"[i]+"xyz"[j]] = dict(signed_second_moment=exact, plus=plus[1].tolist(),
                minus=minus[1].tolist(), change=odd.tolist(), early_error_bound=bound)

    currents, initial = momenta_and_source(side, (0,1), flux)
    plus_state = evolve(route(V, currents), initial, times)[0]
    minus_state = evolve(route(V.conj(), currents), initial, times)[0]
    overlap = np.sum(minus_state.conj()*plus_state, axis=1)
    pair_fidelity = fraction**2+(1-fraction)**2+2*fraction*(1-fraction)*abs(overlap)
    # Compute the full localized-reference flight, using all eight reference states.
    starts_local = np.eye(count)[0]
    full = physical_paths(cfg, currents)
    local = evolve(full, np.kron(initial, starts_local), times)
    sector_average = np.zeros_like(times)
    for m in range(count):
        routes = incidence(amplitudes, 2*np.pi*m*steps/count)
        sector_average += evolve(route(routes, currents), initial, times)[1] / count
    np.testing.assert_allclose(local[1], sector_average, atol=2e-12)
    common_output = local[0][:,initial.size*count:].reshape(len(times),3,initial.size,count).sum(axis=1)
    np.testing.assert_allclose(common_output, 0, atol=2e-12)
    return dict(receiver_gram_real=metric.tolist(), receiver_gram_imaginary=gram.imag.tolist(),
        calibration_phase_cosines=phase_cosines.tolist(),calibration_largest_axis_correlation=np.max(abs(correlations)),
        real_eigenvalues=np.linalg.eigvalsh(metric).tolist(), metric_det=np.linalg.det(metric),
        sector_complex_eigenvalues=np.linalg.eigvalsh(gram).tolist(),
        marked_complex_eigenvalues=np.linalg.eigvalsh(gram_marked).tolist(),
        localized_reference_complex_eigenvalues=sorted((2*amplitudes**2).tolist()),
        lifted_complex_eigenvalues=lifted_squared.tolist(), lifted_gram_determinant=lift_det,
        lifted_uniform_receiver_single_axis_intensity=abs(dark @ lifted[:,0])**2,
        reference_energy_sector=2*cfg["reference_hopping"]*(1-np.cos(angle)),
        reference_energy_localized=2*cfg["reference_hopping"], time=times.tolist(),
        curvature_windows=planes, marked_xy_changes=((2*fraction-1)*np.array(planes["xy"]["change"])).tolist(),
        raw_reference_anchor_coherence_factor_abs=abs(overlap).tolist(),
        reference_anchor_fidelity_after_optimal_phase=pair_fidelity.tolist(),
        localized_reference_xy_total_arrival=local[1].tolist())


def compare(value, stored):
    if isinstance(value,dict):
        assert value.keys() == stored.keys()
        for name, item in value.items():
            compare(item, stored[name])
    else:
        np.testing.assert_allclose(value, stored, rtol=2e-9, atol=2e-11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3636 OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
