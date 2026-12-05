"""Keep the finite battery and recoil when the old flux excites a neutral Dirac pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "independent_results.json"
I2 = np.eye(2)
SPIN = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
DIRECTIONS = np.vstack((np.eye(3), -np.eye(3)))


def equal(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=3e-12)


def scalar(x):
    value = round(float(np.real(x)), 10)
    return value if value else 0.


def dagger(x):
    return x.conj().T


def channels():
    singlet = np.array([0, 1, -1, 0]) / math.sqrt(2)
    s_wave = np.tile(singlet, (6, 1)) / math.sqrt(6)
    p_wave = np.array([np.kron(np.tensordot(n, SPIN, 1), I2) @ singlet
                       for n in DIRECTIONS]) / math.sqrt(6)
    columns = np.stack((s_wave.ravel(), p_wave.ravel()), axis=1)
    equal(dagger(columns) @ columns, I2)
    # Check the two generators of proper cube rotations independently of the traces.
    for axis in (0, 2):
        rot = (I2 - 1j*SPIN[axis]) / math.sqrt(2)
        unit = np.kron(rot, rot)
        for i, n in enumerate(DIRECTIONS):
            old = np.tensordot(n, SPIN, 1)
            new = rot @ old @ dagger(rot)
            matches = [j for j, m in enumerate(DIRECTIONS)
                       if np.allclose(new, np.tensordot(m, SPIN, 1))]
            assert len(matches) == 1
            j = matches[0]
            equal(unit @ s_wave[i], s_wave[j])
            equal(unit @ p_wave[i], p_wave[j])
    return columns


def transfer(columns, phase=0., angles=(math.pi/2, math.pi/2), gap=10.):
    couplings = np.zeros((27, 27), complex)
    couplings[3:, 1:3] = columns @ np.diag([angles[0], angles[1]*np.exp(1j*phase)])
    couplings += dagger(couplings).copy()
    energy = np.diag([0., gap, gap] + [gap]*24)
    equal(energy @ couplings, couplings @ energy)
    eig, vectors = np.linalg.eigh(couplings)
    return (vectors * np.exp(-1j*eig)) @ dagger(vectors)


def records(full, mass, momentum):
    pair = full[3:, 3:].reshape(6, 4, 6, 4)
    blocks = np.array([pair[i, :, i, :] for i in range(6)])
    probability = np.array([np.trace(block).real for block in blocks])
    active = probability.sum()
    assert active > 0
    energy = math.hypot(mass, momentum)
    observed = []
    for n, state in zip(DIRECTIONS, blocks):
        helicity = np.kron(np.tensordot(n, SPIN, 1), I2)
        observed.append(np.trace(helicity @ state).real)
    # The spin instrument uses a single, predeclared z axis for all six momenta.
    spin_up = np.kron((I2+SPIN[2])/2, I2)
    detected = np.array([np.trace(spin_up @ block).real for block in blocks])
    selected = detected/detected.sum()
    pz = momentum*DIRECTIONS[:, 2]
    signal = np.dot(selected, (energy-pz)**2/energy)
    recoil = np.dot(selected, (energy+pz)**2/energy)
    herald_fraction = detected.sum()/active
    equal(herald_fraction, .5)
    equal(probability/active, np.full(6, 1/6))
    return {"emission_probability": scalar(active),
            "mean_helicity_if_emitted": scalar(sum(observed)/active),
            "mean_forward_pz_if_spin_up": scalar(np.dot(selected, pz)),
            "mean_recoil_pz_if_spin_up": scalar(np.dot(selected, -pz)),
            "integrated_null_stress_if_spin_up": [scalar(signal), scalar(recoil)],
            "pair_null_stress_if_spin_up": scalar(signal+recoil)}


def fixed_gap_audit(mass):
    """The main Klein--Gordon benchmark fixes L=2pi and kappa=2 sqrt(2)."""
    physical_gap = 2*math.sqrt(2)
    boxes = {}
    for cap in (20, 40, 80):
        n_max = int((cap/2)**2-mass**2)
        limit = math.isqrt(n_max)
        shell = {a*a+b*b+c*c for a in range(limit+1) for b in range(a+1)
                 for c in range(b+1) if a*a+b*b+c*c <= n_max}
        ordered = sorted(shell)
        miss, start, end = min(
            (abs(2*(math.sqrt(mass*mass+end)-math.sqrt(mass*mass+start))-physical_gap), start, end)
            for index, start in enumerate(ordered) for end in ordered[index+1:])
        assert miss > 0
        boxes[str(cap)] = {"absolute_gap_miss": scalar(miss), "n_start_end": [start,end],
                           "number_of_two_body_shells": len(shell)}
    squares_mod8 = {x*x%8 for x in range(8)}
    attainable = sorted({(a+b+c)%8 for a in squares_mod8 for b in squares_mod8 for c in squares_mod8})
    assert attainable == list(range(7))
    return {"kappa": scalar(physical_gap), "minimum_vacuum_to_two_Dirac_gap": 2*mass,
            "starting_pair_total_momentum": 0, "three_square_residues_mod_8": attainable,
            "near_resonances_by_initial_and_final_pair_energy_cap": boxes}


def complete_moving_shell(gamma, live, old_fields, source, archive):
    # All momentum assignments for two distinguishable massive modes; spin is transported.
    incoming = np.array([[0, 3, 0], [4, -3, 0]])
    total_p = incoming.sum(axis=0)
    ein = np.sqrt(9+np.sum(incoming**2, axis=1))
    gap = 2*math.sqrt(2)
    ef = ein.sum()+gap
    outgoing = []
    for x in range(-9, 10):
        for y in range(-9, 10):
            for z in range(-9, 10):
                p = np.array([x,y,z])
                q = total_p-p
                e = np.sqrt([9+p@p, 9+q@q])
                if abs(e.sum()-ef) < 1e-12:
                    assert set((int(9+p@p), int(9+q@q))) == {34,50}
                    outgoing.append((np.stack((p,q)),e))
    assert len(outgoing) == 24
    transverse = np.array([mom[np.argmax(e),1] for mom,e in outgoing])
    moments = [np.mean(transverse**k) for k in (1,2,3)]
    equal(moments, [0,12.5,0])
    columns = np.stack((np.ones(24),transverse/math.sqrt(12.5)), axis=1)/math.sqrt(24)
    equal(dagger(columns)@columns, I2)
    u = transfer(columns, gap=gap)
    equal(dagger(u)@u, np.eye(27))
    axes = np.array([[1,0,0],[0,1,0],[1,1,0],[1,-1,0],[2,1,2]], float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]

    def stress(mom, energies):
        return np.sum((energies[:,None]-mom@axes.T)**2/energies[:,None],axis=0)

    null_in = stress(incoming,ein)
    null_channels = np.array([stress(mom,e) for mom,e in outgoing])
    shear = np.array([np.sum(mom[:,0]*mom[:,1]/e) for mom,e in outgoing])
    equal(shear,4*transverse/(5*math.sqrt(2)))
    rows = {}
    null_outputs = {}
    for lam in (-1., -.5, 0., .5, 1.):
        rho = np.zeros((27,27), complex)
        rho[:3,:3] = gamma+lam*(live-gamma)
        end = u@rho@dagger(u)
        popul = np.diag(end[3:,3:]).real
        rate = popul.sum()
        equal(rate,4/9)
        equal(popul/rate,(1+transverse**2/12.5+2*lam*transverse/math.sqrt(12.5))/48)
        equal(popul@shear/rate,2*lam)
        inclusive = (1-rate)*null_in+popul@null_channels
        null_outputs[lam] = inclusive
        rows[str(lam)] = {"excitation_probability": scalar(rate),
                          "mean_shear_on_excited_shell": scalar(popul@shear/rate),
                          "unconditional_two_species_nulls": list(map(scalar,inclusive))}
    contrast = null_outputs[1.]-null_outputs[-1.]
    equal(contrast,(32/9)*axes[:,0]*axes[:,1])

    # Re-read exactly the frozen battery/old path; no feedback into this scattering.
    frozen = old_fields["old_output"](source,archive,True)
    splitter = np.array([[1,1],[1,-1]])/math.sqrt(2)
    out = np.einsum("rk,mi,kib->rmb",splitter,u[3:,:3],frozen)
    marked = .5*np.sum(abs(out)**2,axis=2)
    equal(marked.sum(axis=1),[2/9,2/9])
    equal(marked@shear, [4/9,-4/9])
    return {"two_species_initial_momenta": incoming.tolist(), "pair_total_momentum": total_p.tolist(),
            "initial_pair_energy": scalar(ein.sum()), "final_pair_energy": scalar(ef),
            "final_squared_one_body_energies_unordered":[34,50],
            "number_of_distinguishable_momentum_pairs":24, "transverse_moments_1_2_3":moments,
            "axes_before_normalization":[[1,0,0],[0,1,0],[1,1,0],[1,-1,0],[2,1,2]],
            "rows":rows,"full_null_difference_live_minus_phase_reversed":list(map(scalar,contrast)),
            "old_frozen_recombined_rail_weighted_shell_shear":list(map(scalar,marked@shear))}


def run():
    old = runpy.run_path(str(HERE.parent / "1836/check.py"))
    gamma, live, _, _, _, _, _ = old["prep"]()
    old_fields = runpy.run_path(str(HERE.parent / "1835/check.py"))
    params = old_fields["IN"]
    source_dir = old_fields["HERE"]
    source = runpy.run_path(str(source_dir/params["field_code"]))
    archive = json.loads((source_dir/params["field_battery_archive"]).read_bytes())
    old_kg = json.loads((HERE.parents[1]/"archive_1281_1287/1287/results.json").read_bytes())
    assert old_kg["parameters"]["tag"].startswith("two degenerate neutral Dirac")
    mass = 3.
    momentum = 4.
    columns = channels()
    iso = transfer(columns)
    equal(dagger(iso) @ iso, np.eye(27))
    cases = {}
    for lam in (-1., -.5, 0., .5, 1.):
        rho = np.zeros((27, 27), complex)
        rho[:3, :3] = gamma + lam*(live-gamma)
        row = records(iso @ rho @ dagger(iso), mass, momentum)
        equal(row["emission_probability"], round(4/9, 10))
        equal(row["mean_helicity_if_emitted"], lam)
        equal(row["mean_forward_pz_if_spin_up"], round(4*lam/3, 10))
        equal(row["pair_null_stress_if_spin_up"], round(2*(5+16/15), 10))
        cases[str(lam)] = row

    # Do not discard the old output rails or battery before applying the transfer.
    # The deterministic empty input in the pulse-off branch has no pair to condition on.
    splitter = np.array([[1, 1], [1, -1]])/math.sqrt(2)
    old_joint = {}
    for stop in (False, True):
        amp = old_fields["old_output"](source, archive, stop)
        full = np.einsum("xi,aib->axb", iso[:, :3], amp)
        for split, reader in (("native", I2), ("recombined", splitter)):
            registered = np.einsum("kl,lxb->kxb", reader, full)
            probabilities = []
            for leaf in registered:
                state = leaf[3:, 1].reshape(6, 4)
                p = np.vdot(state, state).real/2
                h = sum(np.vdot(v, np.kron(np.tensordot(n, SPIN, 1), I2) @ v).real
                        for n, v in zip(DIRECTIONS, state))/2
                probabilities.append([scalar((p+h)/2), scalar((p-h)/2)])
                equal(leaf[3:, [0, 2]], 0)
            old_joint[f"{'stopped' if stop else 'live'}_{split}"] = probabilities
    equal(old_joint["stopped_recombined"], np.round([[2/9, 0], [0, 2/9]], 10))
    equal(old_joint["live_native"], np.round([[4/9, 0], [0, 0]], 10))
    equal(old_joint["stopped_native"], np.full((2, 2), round(1/9, 10)))

    rho = np.zeros((27, 27), complex)
    rho[:3, :3] = live
    angles = (.7, 1.)
    phase = .37
    u = transfer(columns, phase, angles)
    unbalanced = records(u @ rho @ dagger(u), mass, momentum)
    s, p = np.sin(angles)
    equal(unbalanced["mean_helicity_if_emitted"], round(2*s*p*math.cos(phase)/(s*s+p*p), 10))
    u = transfer(columns, math.pi/2)
    equal(records(u @ rho @ dagger(u), mass, momentum)["mean_helicity_if_emitted"], 0)
    return {"old_1287_dirac_mass": mass, "same_main_box_and_gap": fixed_gap_audit(mass),
            "same_gap_with_preloaded_moving_pair":complete_moving_shell(gamma,live,old_fields,source,archive),
            "alternative_momentum_norm": momentum, "alternative_required_flux_gap": 10.,
            "shell_unit_directions": DIRECTIONS.tolist(), "nominal": cases,
            "joint_prob_old_rail_by_positive_negative_helicity": old_joint,
            "unequal_gain_example": unbalanced, "quadrature_blind_phase_rad": scalar(math.pi/2),
            "scope": "resonant finite pair modes, proper cube rotations, two tagged species, old bank retained"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    result = run()
    if arguments.check:
        if json.loads(OUTPUT.read_bytes()) != result:
            raise ValueError("Independent recorded predictions changed")
        print("1838 independent PASS", hashlib.sha256(OUTPUT.read_bytes()).hexdigest()[:12])
    else:
        OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
