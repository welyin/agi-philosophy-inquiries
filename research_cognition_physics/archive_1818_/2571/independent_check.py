"""Independent null-section charge/curvature check using actual signed source combinations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def inferred_spectrum(charge, shape):
    """Normalize by the independently measured total-charge form."""
    factor = np.linalg.cholesky(charge)
    left = np.linalg.solve(factor, shape)
    normalized = np.linalg.solve(factor, left.T).T
    return np.linalg.eigvalsh((normalized + normalized.T) / 2)[::-1]


def profile_gram(basis, charge_read):
    size = basis.shape[1]
    gram = np.empty((size, size))
    for i in range(size):
        for j in range(i, size):
            plus = charge_read(basis[:, i] + basis[:, j])
            minus = charge_read(basis[:, i] - basis[:, j])
            gram[i, j] = gram[j, i] = (plus - minus) / 4
    return gram


def rounded(x):
    return round(float(x), 10)


def calculate():
    # Coefficients of real orthonormal null-sectional derivative profiles.
    waves = np.array([[1., 1., 0.], [0., 1., 1.], [1., -1., 1.]])
    reference = np.array([0.2, -0.7, 1.9])
    f_model, curvature = 3., 0.75
    def raw_charge(b):
        return 1.7 + np.linalg.norm(reference + b)**2
    def charge(b):
        return (raw_charge(b) + raw_charge(-b))/2 - raw_charge(np.zeros_like(b))
    def odd_read(b):
        drift = np.array([13., -4.])
        response = -2*np.sqrt(curvature/f_model)*b[:2]
        return ((drift + response) - (drift - response))/2
    E = profile_gram(waves, charge)
    pixels = np.column_stack([odd_read(b) for b in waves.T])
    C = pixels.T @ pixels / (4*curvature)
    assert np.allclose(E, waves.T @ waves)
    values = inferred_spectrum(E, C)
    recovered = 1 / values[0]
    assert np.allclose(values, [1/3, 1/3, 0])
    assert np.linalg.matrix_rank(E - recovered*C, tol=1e-9) == 1
    # Complete the identical published records at another f if all three missing directions are allowed.
    alternate = 1.5
    hidden = np.linalg.cholesky(E - alternate*C).T
    visible = -pixels*np.sqrt(alternate/(4*curvature))
    other = np.vstack((visible, hidden))
    assert np.allclose(other.T @ other, E)
    assert np.allclose(-2*np.sqrt(curvature/alternate)*other[:2], pixels)
    dark_wave = waves @ np.array([1., -1., 1.])
    fresh = np.array([2., -1., 2.])
    assert np.allclose(odd_read(dark_wave), 0)
    plus, minus = charge(fresh + dark_wave), charge(fresh - dark_wave)
    overlap = (plus-minus)/4
    predicted = (charge(fresh) - overlap**2/charge(dark_wave)) / recovered
    direct = odd_read(fresh) @ odd_read(fresh)/(4*curvature)
    assert np.isclose(predicted, direct) and np.isclose(direct, 5/3)
    # A genuinely extra mode breaks exact twofold saturation, within the independently specified residual budget.
    second_hidden = 0.15*np.array([1., 0., 0.])
    E_extra = E + np.outer(second_hidden, second_hidden)
    spectrum_extra = inferred_spectrum(E_extra, C)
    assert spectrum_extra[0] - spectrum_extra[1] > 1e-5
    blind_tail = 1 - f_model*spectrum_extra[1]
    tail_budget = 0.02
    assert 0 < blind_tail < tail_budget
    eta_E, delta_C = 0.01, 0.002
    lower = (1-tail_budget)*(1-eta_E)/(spectrum_extra[1] + delta_C)
    upper = (1+eta_E)/(spectrum_extra[0] - delta_C)
    assert lower < f_model < upper
    return {
        "charge_gram": E.round(8).tolist(), "three_single_pulse_bounds": list(map(rounded, np.diag(E)/np.diag(C))),
        "normalized_shape_eigenvalues": [0.0 if abs(x)<1e-12 else rounded(x) for x in values],
        "coupling_with_one_dark_real_mode": rounded(recovered),
        "second_coupling_with_three_dark_modes_and_identical_receipts": alternate,
        "dark_reference_charge": rounded(charge(dark_wave)), "held_out_total_charge": rounded(charge(fresh)),
        "mixing_with_dark_reference_plus_minus": [rounded(plus), rounded(minus)],
        "predicted_held_out_projected_curvature_power_over_4Ruu": rounded(predicted),
        "observed_held_out_projected_curvature_power_over_4Ruu": rounded(direct),
        "second_dark_relative_eigenvalue": rounded(blind_tail),
        "finite_calibration_interval_with_tail": [rounded(lower), rounded(upper)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print("2571 independent", hashlib.sha256(data).hexdigest()[:12])
