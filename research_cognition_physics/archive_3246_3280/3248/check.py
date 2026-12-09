"""Compare clamped clock spectroscopy with the recoil of a mobile two-mode clock."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_bytes())
BASE = json.loads((HERE / CONFIG["material_record"]).read_bytes())


def clock(position, half_gap, detuning, wave_number):
    transfer = half_gap * np.exp(1j * wave_number * position)
    return np.array([[0, transfer.conjugate()], [transfer, detuning]])


def gap(hamiltonian):
    energy = np.linalg.eigvalsh(hamiltonian)
    return energy[1] - energy[0]


def free_block(momentum, mass, kick, detuning, half_gap):
    kinetic = np.array([momentum, momentum + kick])**2 / (2 * mass)
    return np.diag(kinetic) + clock(0, half_gap, detuning, 0)


def driven_probability(amplitude, periods, steps_per_period, material):
    half_gap, detuning, k, hbar = material
    rest = clock(0, half_gap, detuning, k)
    energies, basis = np.linalg.eigh(rest)
    omega = (energies[1] - energies[0]) / hbar
    interval = 2 * np.pi / (omega * steps_per_period)
    state = basis[:, 0].copy()
    for step in range(periods * steps_per_period):
        position = amplitude * np.sin(omega * (step + 0.5) * interval)
        values, vectors = np.linalg.eigh(clock(position, half_gap, detuning, k))
        state = vectors @ (np.exp(-1j * values * interval / hbar) * (vectors.conj().T @ state))
    return abs(np.vdot(basis[:, 1], state))**2


def run():
    c = CONFIG
    b = BASE["origin_resonant_half_gap"]
    hbar = BASE["hbar"]
    unit_p = 2 * np.pi * hbar / BASE["length"]
    kick = unit_p * (BASE["positive_beam_mode"] - BASE["negative_beam_mode"])
    k = kick / hbar
    old_mass = BASE["support_mass"]
    mass = c["second_support_mass"]
    delta = -kick**2 / (2 * old_mass)
    energies, basis = np.linalg.eigh(clock(0, b, delta, k))
    delta_e = energies[1] - energies[0]
    ground = basis[:, 0]
    high_weight = abs(ground[1])**2
    force = np.array([[0, 1j*k*b], [-1j*k*b, 0]])
    transverse = abs(np.vdot(basis[:, 1], force @ ground))**2
    metric = transverse / delta_e**2
    # On the ring the instantaneous eigenstate consists of two plane waves.
    # Different spin and photon-number labels are retained in the two branches.
    hold_p = c["holdout_momentum_mode"] * unit_p
    momenta = np.array([hold_p, hold_p + kick])
    probabilities = abs(ground)**2
    variance = np.dot(probabilities, (momenta - probabilities @ momenta)**2)
    np.testing.assert_allclose(variance, hbar**2 * metric, rtol=1e-12)
    t = c["resonant_periods"] * 2 * np.pi * hbar / delta_e
    drives = []
    for amp in c["clamp_motion_amplitudes"]:
        prob = driven_probability(amp, c["resonant_periods"], c["time_steps_per_period"],
                                  (b, delta, k, hbar))
        twice = driven_probability(amp, c["resonant_periods"], 2*c["time_steps_per_period"],
                                   (b, delta, k, hbar))
        assert abs(prob - twice) < max(1e-10, 4e-6*twice)
        linear = transverse * (amp*t/(2*hbar))**2
        drives.append({"amplitude":amp, "leading_probability":linear, "matrix_probability":twice,
                       "kinetic_energy_inferred_at_finite_drive":(2*hbar/(amp*t))**2 * twice
                          * hbar**2/(2*mass*delta_e**2)})
    # Mimic four independent clock scans, without using the free momentum readout.
    ps = np.array(c["calibration_momentum_modes"]) * unit_p
    ds = np.array(c["calibration_added_detunings"])
    scans = np.array([[gap(free_block(p, mass, kick, delta+d, b))/hbar for d in ds] for p in ps])
    omega2 = scans**2
    mixed = omega2[1,1] - omega2[1,0] - omega2[0,1] + omega2[0,0]
    inferred_kick = mass * hbar**2 * mixed / (2*(ps[1]-ps[0])*(ds[1]-ds[0]))
    np.testing.assert_allclose(inferred_kick, kick, rtol=1e-12)
    inferred_force2 = delta_e**2 * high_weight * (1-high_weight) * (inferred_kick/hbar)**2
    np.testing.assert_allclose(inferred_force2, transverse)
    hold_d = c["holdout_detuning"]
    hold_h = free_block(hold_p, mass, kick, delta+hold_d, b)
    e, u = np.linalg.eigh(hold_h)
    final = u @ (np.exp(-1j*e*c["read_time"]/hbar) * u[0,:].conj())
    hold_delta = delta + hold_d + (2*hold_p*inferred_kick+inferred_kick**2)/(2*mass)
    hold_gap = np.hypot(2*b,hold_delta)
    prob = (2*b/hold_gap * np.sin(hold_gap*c["read_time"]/(2*hbar)))**2
    momentum_change = abs(final[1])**2 * kick
    np.testing.assert_allclose([hold_gap, prob, momentum_change],
                               [e[1]-e[0], abs(final[1])**2, prob*inferred_kick])
    return {"pinned_gap":delta_e, "pinned_upper_bare_weight":high_weight,
            "pinned_mean_force":float(np.vdot(ground,force@ground).real),
            "pinned_force_variance":transverse,"projector_metric":metric,
            "extra_kinetic_original_and_second_mass":[variance/(2*old_mass),variance/(2*mass)],
            "force_spectroscopy":drives,"four_free_clock_frequencies_rows_p_columns_detuning":scans.tolist(),
            "reconstructed_signed_recoil":inferred_kick, "new_setting_gap":hold_gap,
            "new_setting_transfer_probability":prob,"new_setting_mean_support_impulse":momentum_change,
            "new_setting_mean_field_impulse":-momentum_change}


def compare(a,b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=2e-11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3248: clamped force spectroscopy, mobile energy and signed three-port recoil verified")
