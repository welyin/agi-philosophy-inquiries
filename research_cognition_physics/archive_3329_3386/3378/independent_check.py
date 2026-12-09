"""Real-space propagated sixteen-component emitter, followed by a local joint analyzer."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
PAULI = np.asarray([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def calibrate(settings, parent):
    directions = np.vstack((np.zeros(3), np.eye(3)))
    vectors = directions - .25
    lens = np.linalg.norm(vectors, axis=1)
    vectors[:, 0] += settings["shear"] * vectors[:, 1]
    lengths = np.linalg.norm(vectors, axis=1)
    k = parent["kappa_reference"]
    norm = np.array(parent["bare_reference_t_beta"]) * np.sinh(k*lens)
    strengths = norm / np.sinh(k*lengths)
    shift = sum(norm*(1/np.tanh(k*lengths)-1/np.tanh(k*lens)))
    ratio = parent["contact_amplitude_ratio_A_over_B"]
    energies = np.array(parent["onsites_reference"]) + shift * np.array([ratio, 1/ratio])
    angles = np.array(parent["spin_angles_at_reference"])*lengths/lens
    bonds = []
    for z, v, theta in zip(strengths, directions, angles):
        spin = np.einsum("i,ijk->jk", v, PAULI)
        bonds.append(z * (np.cos(theta)*np.eye(2) + 1j*np.sin(theta)*spin))
    return energies, bonds


def solve():
    d = json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    parent = json.loads((BASE/d["parent_inputs"]).read_text(encoding="utf8"))
    energies, bonds = calibrate(d, parent)
    n = d["periodic_cells_each_direction"]
    aa = parent["TR_even_AA_spin_hopping"]
    # Spatial axes x,y,z then A/B, even/odd, marker, spin.
    onsite = energies[:, None] + d["high_orbital_gap"] * np.array([[0, 1], [1, 0]])
    potential = onsite[:, :, None, None]
    def hamiltonian(s):
        out = potential * s
        a = s[:, :, :, 0]
        b = s[:, :, :, 1]
        for j, bond in enumerate(bonds):
            a_arrival = a if j == 0 else np.roll(a, 1, axis=j-1)
            b_arrival = b if j == 0 else np.roll(b, -1, axis=j-1)
            out[:, :, :, 1] += a_arrival[..., ::-1, ::-1, :] @ bond.T
            out[:, :, :, 0] += b_arrival[..., ::-1, ::-1, :] @ bond.conj()
        diff = np.roll(a, 1, axis=0)-np.roll(a, -1, axis=0)
        out[:, :, :, 0] += 1j * aa * (diff[..., ::-1, ::-1, :] @ PAULI[0])
        return out
    def flight(t, nsteps):
        s = np.zeros((n,n,n,2,2,2,2), complex)
        s[0,0,0,0,0,0,0] = 1
        for _ in range(nsteps):
            term = s.copy()
            for order in range(1, 17):
                term = (-1j*t/(nsteps*order))*hamiltonian(term)
                s += term
        return s
    def norm2(s):
        return float(np.vdot(s, s).real)
    s = flight(.8, 8)
    refined = flight(.8, 16)
    err = np.sqrt(norm2(s-refined))
    assert err < 2e-9
    s = refined
    normerr = abs(norm2(s)-1)
    assert normerr < 3e-12
    total = np.vdot(s, hamiltonian(s)).real
    diagonal = np.vdot(s, potential*s).real
    assert abs(total-energies[0]) < 3e-12
    # Turning off all transfer leaves the same on-site energy and gap.
    freeze_work = diagonal-total
    wait = .5
    dimer_tau = np.pi/(4*bonds[0][0,0].real)
    pulse = np.diag(energies) + bonds[0][0,0].real*np.array([[0,1],[1,0]])
    e, v = np.linalg.eigh(pulse)
    u = (v*np.exp(-1j*e*dimer_tau)) @ v.conj().T
    held = np.exp(-1j*potential*wait)*s
    start_B = norm2(s[0,0,0,1,1])
    phases = []
    for phi in (0., np.pi/2, np.pi, 3*np.pi/2):
        local = held[0,0,0].copy()
        local[:,:,1] *= np.exp(-1j*phi)
        state = local.copy()
        # The isolated intra-cell bridge interchanges both endpoint orbital and marker.
        # Both high sectors gain the same extra phase, which drops out of these populations.
        for rail in (0,1):
            for mark in (0,1):
                pair = np.array([local[0,rail,mark], local[1,1-rail,1-mark]])
                f = u @ pair
                state[0,rail,mark], state[1,1-rail,1-mark] = f
        bprob = norm2(state[1,1])
        dsite = np.sum((abs(state)**2-abs(local)**2)*potential).real
        dmark = (norm2(state[:,:,1])-norm2(local[:,:,1]))
        phases.append({"phase":phi, "B_origin_low":bprob,
                       "B_origin_any":norm2(state[1]), "net_analyzer_work":float(dsite),
                       "mark_energy_received":dmark*d["mark_and_bank_quantum_energies"][0],
                       "bank_energy_received":-dmark*d["mark_and_bank_quantum_energies"][1]})
    mean = (phases[0]["B_origin_low"] + phases[2]["B_origin_low"])/2
    jcos = (phases[0]["B_origin_low"]-phases[2]["B_origin_low"])/2
    jsin = (phases[1]["B_origin_low"]-phases[3]["B_origin_low"])/2
    amplit = np.hypot(jcos,jsin)
    incoherent = (abs(u[1,0])**2*norm2(held[0,0,0,0,0])
                  + abs(u[1,1])**2*norm2(held[0,0,0,1,1]))
    assert abs(incoherent-mean) < 3e-13
    qminus = sum(norm2(s[:,:,:,:,rail,1-rail]) for rail in (0,1))
    assert qminus < 1e-24
    return {"preparation":"A origin, low +, marker 0 and uncollected spin +z",
            "N":n,"flight_time":.8,"fixed_wait":wait,"analyzer_duration":dimer_tau,
            "intra_cell_exchange":bonds[0][0,0].real,"site_energies":energies.tolist(),
            "forbidden_Q_weight":qminus,"norm_error":normerr,"step_refinement_l2":err,
            "B_total_pre_freeze":norm2(s[:,:,:,1]), "B_origin_low_pre_analyzer":start_B,
            "work_turn_off_all_transfer":freeze_work,"quadrature_reads":phases,
            "incoherent_B_origin_low":incoherent,"visibility":amplit/mean,
            "sinusoidal_range":[mean-amplit,mean+amplit]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    def tidy(x):
        if isinstance(x, dict):
            return {k:tidy(v) for k,v in x.items()}
        if isinstance(x, list):
            return [tidy(v) for v in x]
        return (round(x,9) or 0.) if isinstance(x,float) else x
    result = tidy(solve())
    path = BASE/"independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf8"))
        print("3378 real-space and local phase analyzer verified")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
