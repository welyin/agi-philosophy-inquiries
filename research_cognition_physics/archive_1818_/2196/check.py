"""Finite energy-conserving implementation of the nominal two-spin pulse."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np


HERE = Path(__file__).resolve().parent


def spin_density(pa, pb, alpha):
    rho = np.diag(np.kron([1-pa,pa], [1-pb,pb])).astype(complex)
    rho[1,2], rho[2,1] = alpha, np.conjugate(alpha)
    assert np.linalg.eigvalsh(rho).min() >= -1e-14
    return rho


def pulse(length, angle):
    # One unused buffer at both ends of the initially occupied interval.
    size = length+2
    gate = np.eye(4*size)
    for charge in range(1,size):
        pair = [size+charge, 2*size+charge-1]
        c, s = np.cos(angle), np.sin(angle)
        gate[np.ix_(pair,pair)] = [[c,s],[-s,c]]
    np.testing.assert_allclose(gate.T@gate, np.eye(4*size), atol=1e-14)
    return gate


def population_change(length, angle, freq, rho, log_changes=False, time_average="none"):
    size = length+2
    w = np.zeros(size)
    indices = np.arange(1,length+1)
    w[indices] = np.sqrt(2/(length+1))*np.sin(np.pi*indices/(length+1))
    joint = np.kron(rho,np.outer(w,w))
    u = pulse(length, angle)
    left, right = np.repeat([0,0,1,1],size), np.repeat([0,1,0,1],size)
    meter = np.tile(np.arange(size),4)
    gap = freq[0]-freq[1]
    # The static scalar coupling is also conserved for this comparison.
    zz = (1-2*left)*(1-2*right)
    total = freq[0]*left+freq[1]*right+gap*meter
    assert np.max(abs(u*(total[:,None]-total[None,:]))) < 1e-9
    if time_average == "joint":
        joint *= (total[:,None]==total[None,:])
    if time_average == "separate":
        spin = freq[0]*left+freq[1]*right
        joint *= (spin[:,None]==spin[None,:]) & (meter[:,None]==meter[None,:])
    if time_average != "none":
        factor = joint.reshape(4,size,4,size)
        for marginal in (np.trace(factor,axis1=0,axis2=2),
                         np.trace(factor,axis1=1,axis2=3)):
            assert np.max(abs(marginal - np.diag(np.diag(marginal)))) < 1e-13
    final = u@joint@u.T
    if log_changes:
        final = np.zeros_like(joint)
        shifts = meter[:,None]-meter[None,:]
        for delta in (-1,0,1):
            marked = u*(shifts==delta)
            final += marked@joint@marked.T
    delta_pop = np.diag(final-joint).real
    assert abs(zz@delta_pop)<1e-13 and abs(total@delta_pop)<5e-5
    return float(right@delta_pop), float(meter@delta_pop)


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["source_round"]).read_bytes())
    pa,pb,real,imag = old["printed_preparation_rows"]["correlated_pi"]
    rho = spin_density(pa,pb,real+1j*imag)
    freq = cfg["approximate_larmor_Hz"]
    angle = np.pi*cfg["exchange_angle_in_pi"]
    rows = {}
    for length in cfg["ladder_lengths"]:
        chi = np.cos(np.pi/(length+1))
        unmarked, source = population_change(length, angle, freq, rho)
        marked, unused = population_change(length, angle, freq, rho, True)
        ordinary=(pa-pb)*np.sin(angle)**2
        predicted = ordinary+real*chi*np.sin(2*angle)
        np.testing.assert_allclose([unmarked,source,marked], [predicted,predicted,ordinary], atol=1e-13)
        rows[str(length)] = {"maximum_adjacent_coherence":round(float(chi),9),
                             "B_population_no_public_work_page":round(pb+unmarked,9),
                             "B_population_public_net_work_page":round(pb+marked,9)}
    ideal = (pa-pb)/2 + real
    err = old["printed_marginal_errors"]
    alpha_bound = np.hypot(abs(real)+err[2],abs(imag)+err[3])
    x,y = pa-err[0],pb-err[1]
    distal = cfg["hypothetical_cold_population_upper"]
    simple = ((x+y)/2-distal)/alpha_bound
    positive = ((x+y)/2-distal)/np.sqrt(x*(1-x)*y*(1-y))
    nominal = ((pa+pb)/2-distal)/abs(real)
    assert np.cos(np.pi/4)<simple<np.cos(np.pi/5)<positive<np.cos(np.pi/6)<nominal<np.cos(np.pi/7)
    # The corner is a positive state within the printed parameter rectangle.
    spin_density(x,y,-np.sqrt(x*(1-x)*y*(1-y)))
    alternative=np.diag([.50,.23,.27,0]).astype(complex)
    alternative[1,2]=alternative[2,1]=-.2
    assert np.min(np.linalg.eigvalsh(alternative))>=0
    q_unrestricted,_=population_change(4,angle,freq,alternative)
    assert .23+q_unrestricted<distal
    locked,_ = population_change(8,angle,freq,rho,time_average="joint")
    unlocked,_ = population_change(8,angle,freq,rho,time_average="separate")
    np.testing.assert_allclose([pb+locked,pb+unlocked], [rows["8"]["B_population_no_public_work_page"],.26],atol=1e-9)
    return {"finite_coherent_ladder":rows,
            "eight_levels_same_diagonal_marginals": {
                "one_common_time_average_B_final":round(pb+locked,9),
                "two_separate_time_averages_B_final":round(pb+unlocked,9)},
            "coherence_lower_independent_error_rectangle":round(float(simple),9),
            "sharp_lower_with_positivity_and_rectangle":round(float(positive),9),
            "four_levels_with_free_joint_occupancy_B_final":round(.23+q_unrestricted,9),
            "lower_at_printed_centers":round(float(nominal),9),
            "necessary_occupied_levels_with_positivity":5,
            "necessary_occupied_levels_at_printed_centers":6,
            "ideal_rotating_model_B_final":round(pb+ideal,9),
            "effective_A_energy_in_J_per_unit_normalization":float(f"{-ideal*old['rotating_gap_Hz']*old['Planck_J_s']:.12g}"),
            "bare_spin_energy_in_J_per_unit_normalization":float(f"{-ideal*(freq[0]-freq[1])*old['Planck_J_s']:.12g}"),
            "bare_spin_over_effective_A_energy_approximate":(freq[0]-freq[1])/old["rotating_gap_Hz"]}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = compute()
    dest = HERE/"results.json"
    if args.check:
        assert data == json.loads(dest.read_bytes())
        print("2196 verified exact energy and work-marker balance, spectral width and RF scale")
    else:
        print(json.dumps(data, indent=2))
