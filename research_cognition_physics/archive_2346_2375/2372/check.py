"""Same spin-1 pointer/program, energy-selective flag, and one finite heat reservoir."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent


def spin_basis():
    identity = np.eye(3)
    tensors = [np.diag([1., -1., 0.]) / math.sqrt(2),
               np.diag([1., 1., -2.]) / math.sqrt(6)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        t = np.zeros((3, 3))
        t[i, j] = t[j, i] = 1 / math.sqrt(2)
        tensors.append(t)
    basis = np.array([identity / math.sqrt(3), *tensors])
    kraus = basis.copy()
    kraus[1:] *= math.sqrt(2/5)
    assert np.allclose(np.einsum("eij,eik->jk", kraus, kraus), identity)
    return basis, kraus


def spin_readout_vectors():
    scalar = np.zeros((6, 6))
    scalar[0, 0] = 1
    quintet = np.diag([0, *([1/math.sqrt(5)] * 5)])
    return scalar, quintet


def joint_read(scalar, quintet, r):
    # The middle block pairs the lower spin energy with the upper reference state.
    a, b = math.sqrt(2/27), 5/math.sqrt(27)
    strength = 1/(a*a/r + b*b/(1-r))
    read = np.zeros((6, 6, 2))
    read[:, :, 1] = math.sqrt(strength/r)*a*scalar
    read[:, :, 0] = math.sqrt(strength/(1-r))*b*quintet
    assert np.isclose(np.linalg.norm(read), 1)
    return strength, read


def branch_kraus(read, program, battery, native):
    # Contract the actual pointer, a supplied pair of programs and the reference.
    return np.einsum("epr,p,r,eij->ij", read.conj(), program, battery, native)


def projector(ket):
    return np.outer(ket, ket.conj())


def check_native_phase_basis(basis, native):
    # Recompute the six old pointer amplitudes from the frozen three-contact write.
    old = runpy.run_path(str(HERE.parent / "2361" / "check.py"))
    source = json.loads((HERE.parent / "2355" / "results.json").read_text(encoding="utf8"))
    first, middle, last = source["pulse_times_Jt_over_hbar"]
    exchange = old["exchange_matrices"]
    evolve = old["propagator"]
    x, z = exchange(3, 0, 1), exchange(3, 1, 2)
    write = evolve(2*x+z, last) @ evolve(z, middle) @ evolve(2*x+z, first)
    isometry = write @ np.kron(np.eye(3), old["SINGLET"][:, None])
    measured = np.einsum("ep,apj->eaj", basis.reshape(6, 9), isometry.reshape(3, 9, 3))
    for sector in ([0], list(range(1, 6))):
        phase = np.vdot(native[sector], measured[sector])
        assert phase != 0
        assert np.allclose(measured[sector], (phase/abs(phase))*native[sector],
                           atol=3e-9, rtol=0)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(format(x, ".12g"))
    return x


def calculate(p):
    a, b = math.sqrt(2/27), 5/math.sqrt(27)
    basis, native = spin_basis()
    check_native_phase_basis(basis, native)
    scalar, quintet = spin_readout_vectors()
    w = a*scalar + b*quintet
    sector_energy = np.array([-2., 1., 1., 1., 1., 1.])
    h_e = p["illustrative_endpoint_exchange_J_E"] * sector_energy
    h_p = p["illustrative_endpoint_exchange_J_P_detuned"] * sector_energy
    matched = p["illustrative_endpoint_exchange_J_P_matched"] * sector_energy
    bare = h_e[:, None] + h_p[None, :]
    same = h_e[:, None] + matched[None, :]
    gap = bare[-1, -1] - bare[0, 0]
    assert gap > 0
    assert p["phase_reference_gap_equals_detector_detuning"]
    assert p["reservoir_and_payer_gap_equals_phase_reference_gap"]

    def commutator_norm(energies, ket):
        # [H, |v><v|] has two possible nonzero singular values, both sqrt(Var_v H).
        return float(np.linalg.norm((energies - np.sum(energies*(ket**2)))*ket))

    bare_commutator = commutator_norm(bare, w)
    assert np.isclose(bare_commutator, gap*a*b)
    assert commutator_norm(same, w) < 1e-14
    # Sharp-energy native preparation |0>_E costs energy if a permanent sector
    # splitting is already on during the write. This tests the original isometry.
    native_delta = h_e-h_e[0]
    first_moment = np.einsum("e,eij,eik->jk", native_delta, native, native)
    second_moment = np.einsum("e,eij,eik->jk", native_delta**2, native, native)
    write_cost = 2*p["illustrative_endpoint_exchange_J_E"]
    assert np.allclose(first_moment, write_cost*np.eye(3))
    write_defect = math.sqrt(second_moment[0, 0])
    assert np.allclose(second_moment, write_defect**2*np.eye(3))
    combined = bare[:, :, None] + np.array([0., gap])
    r_star = a/(a+b)
    peak, best_read = joint_read(scalar, quintet, r_star)
    half, balanced = joint_read(scalar, quintet, 0.5)
    assert np.isclose(peak, 1/(a+b)**2) and np.isclose(half, 0.5)
    assert commutator_norm(combined, balanced) < 1e-14
    grid = np.linspace(0.001, 0.999, 999)
    assert np.all(1/(a*a/grid + b*b/(1-grid)) <= peak + 1e-14)

    rng = np.random.default_rng(p["seed"])
    for _ in range(p["axis_draws"]):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        prog = np.einsum("pij,i,j->p", basis, u, u)
        for r, rate, read in ((0.5, half, balanced), (r_star, peak, best_read)):
            material = branch_kraus(read, prog, np.sqrt([1-r, r]), native)
            expected = math.sqrt(rate)*a*projector(u)
            assert np.allclose(material, expected, atol=1e-14, rtol=0)

    # Blind relative-direction challenges; only the phase material changes.
    z, x = np.eye(3)[2], np.eye(3)[0]
    prog = np.einsum("pij,i,j->p", basis, z, z)
    phases = {"plus": [(1., np.array([1., 1.])/math.sqrt(2))],
              "dephased": [(0.5, np.eye(2)[i]) for i in range(2)],
              "minus": [(1., np.array([1., -1.])/math.sqrt(2))]}
    blind = {}
    for key in p["phase_cases"]:
        masks = [(prob, branch_kraus(balanced, prog, ket, native)) for prob, ket in phases[key]]
        blind[key] = [sum(prob*np.linalg.norm(k @ v)**2 for prob, k in masks) for v in (z, x)]
    assert np.allclose([blind[k] for k in ("plus", "dephased", "minus")],
                       np.array([[9, 0], [5, 2], [1, 4]])/243)

    # Normalized Choi state tests an arbitrary distant partner through each CP map.
    phi = np.eye(3).ravel()/math.sqrt(3)
    selected = branch_kraus(balanced, prog, phases["plus"][0][1], native)
    accepted_state = projector(np.kron(selected, np.eye(3)) @ phi)
    native_state = sum(projector(np.kron(k, np.eye(3)) @ phi) for k in native)
    rejected_state = native_state-accepted_state
    assert np.linalg.eigvalsh(rejected_state).min() > -1e-13
    assert np.isclose(accepted_state.trace(), 1/81)
    assert np.allclose(accepted_state*81, projector(np.kron(z, z)))

    # Physical payer B and reservoir T are read at fixed additive endpoints.
    assert p["inverse_temperature_times_gap"] == "ln(3)"
    g = 1/(1+math.exp(-math.log(3)))
    swap = np.eye(4)[[0, 2, 1, 3]]
    energy = gap*np.diag([0., 1., 1., 2.])
    assert np.allclose(swap @ energy, energy @ swap)
    cq = {"success_heat_plus": np.zeros((9, 9)), "success_heat_zero": np.zeros((9, 9)),
          "failure_heat_zero": np.zeros((9, 9))}
    for success, spin_state in ((False, rejected_state), (True, accepted_state)):
        gate = swap if success else np.eye(4)
        for bath_in, weight in enumerate((g, 1-g)):
            init = np.eye(4)[:, 2+bath_in]  # (payer=excited, reservoir=bath_in).
            final = gate @ init
            payer_out, bath_out = divmod(int(np.argmax(abs(final))), 2)
            assert payer_out-1 == -(bath_out-bath_in)
            key = ("failure_heat_zero" if not success else
                   "success_heat_plus" if bath_out > bath_in else "success_heat_zero")
            cq[key] += weight*spin_state
    assert np.allclose(sum(cq.values()), native_state)
    assert np.allclose(cq["success_heat_plus"], g*accepted_state)
    fractions = {key: float(value.trace()) for key, value in cq.items()}
    assert np.isclose(sum(fractions.values()), 1)
    return clean({"round": p["round"], "illustrative_energy_unit": "common arbitrary energy unit",
                  "pointer_program_gap_difference": gap,
                  "bare_w_projector_commutator_opnorm": bare_commutator,
                  "matched_or_middle_block_commutator_zero": True,
                  "no_extra_phase_detuned_exact_coefficient": 0,
                  "matched_abstract_read_coefficient": a*a,
                  "native_write_mean_energy_shift_with_pointer_initially_scalar": write_cost,
                  "native_write_energy_intertwining_defect_without_payer": write_defect,
                  "single_phase_qubit_optimal_upper_level_population": r_star,
                  "single_phase_qubit_best_effect_strength": peak,
                  "single_phase_qubit_best_business_coefficient": a*a*peak,
                  "balanced_phase_qubit_business_coefficient": a*a*half,
                  "blind_rates_aligned_perpendicular_per_prepared_trial": blind,
                  "heat_bath_initial_ground_probability": g,
                  "bath_equilibrium_heat_capacity_over_kB": math.log(3)**2*g*(1-g),
                  "ready_maximally_entangled_input_joint_weights": fractions,
                  "mean_bath_heat_in_energy_units_same_input": gap*fractions["success_heat_plus"],
                  "heat_conditioned_accepted_partner_product_overlap": 1.0})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    params = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    result = (json.dumps(calculate(params), indent=2, allow_nan=False) + "\n").encode("utf8")
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != result:
            raise SystemExit("2372 result mismatch")
    else:
        with path.open("xb") as out:
            out.write(result)
    print("2372", hashlib.sha256(result).hexdigest()[:12])
