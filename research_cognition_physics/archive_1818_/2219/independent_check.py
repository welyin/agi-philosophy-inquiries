"""Scalar spin teleportation audit of an electron--spin-one total-spin instrument."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(2)
PAULI = [np.array([[0., 1.], [1., 0.]]), np.array([[0., -1j], [1j, 0.]]),
         np.diag([1., -1.])]


def close(x, y):
    np.testing.assert_allclose(x, y, atol=5e-13, rtol=5e-13)


def singlet_matrix(dim):
    return np.diag((-1.)**np.arange(dim)) @ np.eye(dim)[::-1]/np.sqrt(dim)


def angular_sectors():
    ladder = np.sqrt(2.)*np.diag([1., 1.], 1)
    spin = [(ladder + ladder.T)/2, (ladder - ladder.T)/(2j), np.diag([1., 0., -1.])]
    coupling = sum(np.kron(sigma, nu) for sigma, nu in zip(PAULI, spin))
    small = (np.eye(6) - coupling)/3
    large = np.eye(6) - small
    for sector, rank in ((small, 2), (large, 4)):
        close(sector @ sector, sector)
        close(sector.trace(), rank)
        close(np.trace(sector.reshape(2,3,2,3), axis1=1, axis2=3), rank*EYE/2)
    return {"1/2": small, "3/2": large}


def return_kraus(rotation):
    # s is the original A and the traveller w prepared as a singlet after the first SWAP.
    s = singlet_matrix(2)
    triplet = [np.diag([1., 0.]), PAULI[0]/np.sqrt(2), np.diag([0., 1.])]
    # Indices of a Bell bra are v,w.  Rotation acts on w while it travels.
    return [s @ rotation.T @ bra.conj().T for bra in [s]+triplet]


def same_thermal_marginals():
    cfg = json.loads((HERE/"inputs.json").read_bytes())["pulse"]
    hbar, tau, kappa = (cfg[k] for k in ("hbar","duration","phase_gradient"))
    center = hbar*2*math.pi/(3*tau)
    w = 1/(1 + 2*math.exp(-1.5*cfg["beta"]*center))
    old = 1/3
    t = np.array([-1., .5])
    heat = center*(t[None,:] - t[:,None])
    momentum = -hbar*kappa*t/2  # All output ports, conditioned on new sector.
    rows = {}
    for name, c in (("lower",max(0.,old+w-1)), ("product",old*w), ("upper",min(old,w))):
        joint = np.array([[c,old-c],[w-c,1-old-w+c]])
        close(joint.sum(axis=0),[w,1-w])
        close(joint.sum(axis=1),[old,1-old])
        assert joint.min() > -1e-14
        mean = np.sum(joint*heat)
        signed = np.sum(joint*heat*momentum)
        close(mean,center*(.5-1.5*w))
        close(signed,-center*hbar*kappa*(.75*joint[1,0]+.375*joint[0,1]))
        if name=="product":
            close(signed,-center*hbar*kappa*(.25+.75*w)/2)
        rows[name] = {"old_and_new_bright": round(float(c),10),
                      "mean_heat":round(float(mean),10),
                      "mean_heat_times_momentum":round(float(signed),10),
                      "heat_negative":round(float(joint[1,0]),10),
                      "heat_positive":round(float(joint[0,1]),10)}
    return rows


def audit():
    sectors = angular_sectors()
    initial = np.einsum("ar,bs->abrs",singlet_matrix(2),singlet_matrix(3)).reshape(-1)
    close(np.vdot(initial,initial),1.)
    channels = return_kraus(EYE)
    close(channels[0], EYE/2)
    for i in range(2):
        for j in range(2):
            basis = np.outer(EYE[i],EYE[j])
            direct = sum(k @ basis @ k.conj().T for k in channels[1:])
            close(direct, sum(s @ basis @ s for s in PAULI)/4)
    norms = {}
    rotations = {}
    for beta in (0., math.pi/3, math.pi/2, math.pi):
        u = np.cos(beta/2)*EYE - 1j*np.sin(beta/2)*PAULI[0]
        entering = np.kron(u,np.eye(3))
        ks = return_kraus(u)
        rows = {}
        for name, sector in sectors.items():
            moved = entering.conj().T @ sector @ entering
            ideal = np.kron(moved, np.eye(6)) @ initial
            p = np.vdot(ideal,ideal).real
            before_return = np.kron(sector @ entering, np.eye(6)) @ initial
            post = [np.kron(k,np.eye(18)) @ before_return for k in ks]
            close(post[0],ideal/2)
            close(sum(np.vdot(w,w).real for w in post),p)
            close(abs(np.vdot(initial,post[0]))**2,p**2/4)
            close(sum(abs(np.vdot(initial,w))**2 for w in post[1:]),0.)
            close(sum(abs(np.vdot(ideal,w))**2 for w in post[1:]),0.)
            if beta == 0.:
                norms[name] = {
                    "F_flag":round(p,12), "F_and_good_packet":round(p/4,12),
                    "F_and_both_local_singlets_ideal":round(p**2,12),
                    "F_and_both_local_singlets_with_triplets_forwarded":round(p**2/4,12)}
            test = (moved @ (sectors["3/2"]/4)).trace().real
            rows[name] = round(float(test),12)
        close(rows["3/2"],(7+2*np.cos(beta))/9)
        rotations[str(round(beta/np.pi,6))] = rows
    # A practical coarse singlet label, example of independently known scalar response.
    a, b = .92, .04
    herald = (a + 3*b)/4
    target_fraction = a/(a + 3*b)
    return {
        "spin_half_return_given_a_pure_singlet_source": .25,
        "whole_ideal_Choi_overlap_without_return_correction":.25,
        "ideal_flag_and_two_endpoint_singlet_checks_per_prepared_trial":norms,
        "common_transport_rotation_in_units_pi_on_both_passengers_then_fixed_high_total_spin_challenge":rotations,
        "same_old_unpolarized_and_new_Gibbs_marginals_different_pairing":same_thermal_marginals(),
        "illustrative_scalar_herald_confusion_not_experimental":{
            "given_singlet": a,"given_triplet":b,"total_herald":round(herald,12),
            "conditional_Choi_overlap":round(target_fraction,12)},
        "actual_GaAs_distinct_protocol":{
            "figure2_classical_single_shots":65536,"figure4_fit_maximum_singlet_teleportation":.71,
            "reported_fit_uncertainty":.04,
            "source":"https://doi.org/10.1038/s41467-020-16745-0"}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    data = audit()
    if cli.parse_args().check:
        assert data == json.loads((HERE/"independent_results.json").read_bytes())
        digest = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
        print("2219 scalar herald, double local return and blind link rotation PASS",digest[:12])
    else:
        print(json.dumps(data,indent=2))
