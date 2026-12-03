"""From one paid heat-and-torque event to a two-site angular source test."""
import argparse
import hashlib
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_bytes())
spec = spec_from_file_location("four_spin", HERE/DATA["material_model"])
material = module_from_spec(spec)
spec.loader.exec_module(material)


def partial_transpose(rho, d):
    return rho.reshape(d, d, d, d).transpose(0, 3, 2, 1).reshape(d*d, d*d)


def rounded(x):
    return round(float(x), 11) + 0.


def finite_reference(m, raising):
    d = len(m)
    assert list(m) == [-2,-1,0,1,2]
    steps = raising @ raising
    v = np.array([1., 0., np.sqrt(2), 0., 1.])/2
    common = np.zeros((d*d, d*d), complex)
    marginal = np.zeros((d,d), complex)
    for angle in 2*np.pi*np.arange(9)/9:
        single = np.exp(1j*m*angle)*v
        state = np.outer(single, single.conj())
        marginal += state/9
        common += np.kron(state, state)/9
    opposite_steps = np.kron(steps.T, steps)
    gamma = np.trace(common @ opposite_steps)
    independent = np.trace(np.kron(marginal, marginal) @ opposite_steps)
    assert np.isclose(gamma, .5) and abs(independent) < 1e-12
    assert np.allclose(marginal, np.diag(np.diag(marginal)))
    assert np.linalg.eigvalsh(partial_transpose(common,d)).min() > -1e-12
    local_shift = np.kron(steps, steps.T)
    local_meter = (local_shift + local_shift.T)/2
    total_m = np.diag((m[:,None] + m[None,:]).ravel())
    assert np.allclose(local_meter@total_m, total_m@local_meter)
    sharp_local_contrast = np.linalg.eigvalsh((steps+steps.T)/2).max()
    assert np.isclose(sharp_local_contrast**2, gamma)
    return rounded(gamma.real)


def run():
    p, q, seed = material.encode_material()
    t = np.pi * DATA["force_window_in_pi"]
    drift = DATA["free_drift_after_disconnect"]
    kappa = DATA["two_rotor_kinetic_coefficient"]
    a = DATA["relative_kick_strength"]
    eta = DATA["left_readout_contrast"] * DATA["right_readout_contrast"]
    high = DATA["source_m_cap"]
    m = np.arange(-high, high+1)
    d = len(m)
    raise_one = np.diag(np.ones(d-1), -1)
    sine = (raise_one-raise_one.T)/(2j)
    raise_two = raise_one @ raise_one
    shared_gain = finite_reference(m, raise_one)
    embed = np.eye(d*d)[:, np.arange(d)*d+np.arange(d-1, -1, -1)]
    bare = np.kron(p, np.eye(2)) + np.kron(q, np.array([[0, 1], [1, 0]]))
    h = (np.kron(bare, np.eye(d)) + np.kron(np.eye(4), np.diag(kappa*m*m))
         + a*np.kron(np.kron(p, np.eye(2)), sine))
    kick = material.evolution(h, t)
    free = np.diag(np.exp(-1j*kappa*m*m*drift))
    rotor = np.eye(d)[:, DATA["initial_relative_number"]+high]
    rows = {}
    for phase in (1, -1):
        body = np.kron(material.evolution(p, phase*np.pi/4) @ seed, [1., 0.])
        incoming = np.kron(body, rotor)
        assert np.allclose(np.vdot(incoming, np.kron(np.eye(4), raise_two) @ incoming), 0.)
        psi = (np.kron(np.eye(4), free) @ kick @ incoming).reshape(2, 2, d)
        total = np.zeros((d, d), dtype=complex)
        data = {}
        for label, selected in (("all", psi.reshape(-1,d)),
                                ("thermal_three", psi[:,1,:]), ("thermal_zero", psi[:,0,:])):
            rho = selected.T @ selected.conj()
            weight = np.trace(rho).real
            if label != "all":
                total += rho
            z = np.trace(rho @ raise_two)
            physical = embed @ rho @ embed.T
            neg = -np.minimum(np.linalg.eigvalsh(partial_transpose(physical, d)), 0).sum()
            assert neg+1e-12 >= abs(z)
            # Actual individual signed effects have zero mean at both sites.
            bare_cosine = (raise_two+raise_two.T)/2
            assert abs(np.trace(physical @ np.kron(bare_cosine, np.eye(d)))) < 1e-12
            def correlation(delta):
                local = np.exp(-2j*delta)*raise_two
                c_left = (local+local.conj().T)/2
                product = np.kron(c_left, bare_cosine)
                mean = np.trace(physical @ product).real * eta
                assert np.isclose(mean, eta/2*(np.exp(-2j*delta)*z).real)
                assert abs(np.trace(np.diag(np.diag(physical)) @ product)) < 1e-12
                return mean
            c0, c45, c22 = (correlation(delta) for delta in (0, np.pi/4, np.pi/8))
            assert np.isclose(c22, (c0+c45)/np.sqrt(2))
            data[label] = {"trial_weight":rounded(weight),
                           "z2_real":rounded(z.real), "z2_imag":rounded(z.imag),
                           "negative_partial_transpose_weight":rounded(neg),
                           "correlation_0":rounded(c0), "correlation_pi_over_4":rounded(c45),
                           "heldout_correlation_pi_over_8":rounded(c22),
                           "relative_only_separable_reference_heldout":rounded(shared_gain*c22),
                           "both_positive_and_selected_pi_over_8":rounded((weight+c22)/4),
                           "after_m_is_recorded_both_positive_and_selected":rounded(weight/4)}
        assert np.allclose(total, psi.reshape(-1,d).T @ psi.reshape(-1,d).conj())
        assert max(abs(data["all"][k]) for k in ("z2_real","z2_imag")) > 1e-5
        rows[str(phase)] = data
    return {"calibrated_readout_product":rounded(eta),
            "independent_of_source_shared_five_level_compass_gain":shared_gain,
            "same_two_rotors_initially_unentangled_and_in_definite_m":True,
            "both_material_preparations":rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    blob = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(blob):
            raise ValueError("2250 spatial correlation changed")
    else:
        path.write_bytes(blob)
    print("2250 spatial", hashlib.sha256(blob).hexdigest()[:12])
