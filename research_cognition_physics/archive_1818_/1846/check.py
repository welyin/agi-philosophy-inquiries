"""Read the old capture axis from the remaining material and update the actual ledger."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
OUT = HERE / "results.json"


def tidy(x):
    return round(float(x), 10) or 0.


def same(x, y):
    np.testing.assert_allclose(x, y, atol=3e-10, rtol=0)


def load_ledger():
    path = (HERE / CFG["ledger_code"]).resolve()
    sys.path.insert(0, str(path.parent))
    try:
        return runpy.run_path(str(path))
    finally:
        sys.path.pop(0)


def energy_four(k, mass):
    return np.r_[math.sqrt(mass**2+k@k), k]


def entropy(probability):
    return -sum(p*math.log(p) for p in (probability, 1-probability) if p)


def run():
    capture = runpy.run_path(str(HERE / CFG["capture_code"]))
    frozen = json.loads((HERE / CFG["capture_results"]).read_bytes())
    rates = capture["records_from_original_pair"]()
    thermal = json.loads((HERE / CFG["thermal_results"]).read_bytes())
    beta_gap = -math.log(float(Fraction(thermal["Gibbs_ratio_excited_to_ground"])))
    ledger = load_ledger()
    mass = frozen["receiver_mass"]
    m, p = capture["CFG"]["old_mass_and_abs_momentum"]
    omega = math.hypot(m, p)
    energy = mass+omega
    gap = 2*omega
    resonance = math.sqrt(energy**2-p**2)
    beta = p/energy
    gamma = energy/resonance
    qstar = mass*p/resonance
    estar = math.hypot(mass, qstar)
    same(beta*estar, qstar)
    same(estar, gamma*mass)
    flat = gamma*qstar
    span = qstar*math.hypot(gamma, 1)
    kmax = 2*mass*beta**2/(1-beta**2)
    kcross = 2*mass*beta**2/(2-beta**2)
    epsilon = CFG["per_candidate_shell_error_mass_squared"]
    zlo = max(-1., (-2*epsilon/p-flat)/span)
    zhi = min(1., (2*epsilon/p-flat)/span)
    colors = {}
    # Angular quadrature in coordinates aligned to (gamma,-1,0), not to the boost.
    tvec = np.array([gamma,-1,0])/math.hypot(gamma,1)
    other = np.array([1,gamma,0])/math.hypot(gamma,1)
    angles = np.arange(16)*2*math.pi/16
    nodes, weights = np.polynomial.legendre.leggauss(12)

    def band_integral(low, high, dipole):
        accum = 0.
        for x, weight in zip(nodes, weights):
            z = (low+high+(high-low)*x)/2
            for az in angles:
                u = z*tvec + math.sqrt(1-z*z)*(math.cos(az)*other
                                                + np.array([0,0,math.sin(az)]))
                mom = qstar*u
                mom[0] = gamma*qstar*(u[0]+1)
                daughter = energy_four(mom, mass)
                escaped = np.array([energy,p,0,0])-daughter
                same(escaped[0]**2-escaped[1:]@escaped[1:], m*m)
                same(p*mom[0]-energy*(daughter[0]-mass), 0)
                same(mom[0]-mom[1],flat+span*z)
                accum += weight*(high-low)/4*(1+dipole*u[1])/len(angles)
        return accum

    for dipole in CFG["comparison_angular_dipoles"]:
        sx = np.array([[0,1],[1,0]],complex)
        sy = np.array([[0,-1j],[1j,0]])
        sz = np.diag([1.,-1.])
        spin = (np.eye(2)+dipole*sy)/2
        for u in (np.array([0.,1.,0.]), np.array([1.,2.,3.])/math.sqrt(14)):
            ks = (np.eye(2)+u[0]*sx+u[1]*sy+u[2]*sz)/math.sqrt(8*math.pi)
            same(np.trace(ks@spin@ks.conj().T), (1+dipole*u[1])/(4*math.pi))
        band = (zhi-zlo)/2 - dipole*(zhi**2-zlo**2)/(4*math.hypot(gamma,1))
        same(band_integral(zlo,zhi,dipole),band)
        same(band_integral(-1,1,dipole),1)
        colors[str(dipole)] = {"true_shell_difference_within_2eps":tidy(band),
                               "transverse_mean_momentum":tidy(dipole*qstar/3)}

    for frac in (0.05,0.4,0.9,1):
        kin = frac*kcross
        axial = kin/beta
        z = math.sqrt(max(0,kin*(2*mass+kin)-2*axial**2))
        both = np.array([mass+kin,axial,axial,z])
        for i in (0,1):
            parent = np.array([energy,*(p*np.eye(3)[i])])
            missing = parent-both
            same(missing[0]**2-missing[1:]@missing[1:], m*m)
    same(kcross/kmax, 1/(gamma**2+1))
    # Genuine local material samples at 75% kinetic endpoint; tested in both
    # end frames (B reverses the registered coordinate orientation).
    material = {}
    for axis in (0,1):
        kin = .75*kmax
        axial = kin/beta
        trans = math.sqrt(kin*(kin+2*mass)-axial**2)
        local = np.zeros(3)
        local[axis] = axial
        local[2] = trans
        for end in (1,-1):
            recoil = energy_four(end*local,mass)
            residual = p*end*recoil[1:3]-energy*(recoil[0]-mass)
            choices = np.flatnonzero(np.abs(residual)<=epsilon)
            same(choices, [axis])
        material[axis] = int(choices[0])

    cross_checked = 0
    for label, h in material.items():
        for left, right in ((0,0),(1,0),(0,1),(1,1)):
            for damaged in ledger["faults"](h,h):
                old, new = ledger["commit"](damaged,left,right)
                same(old, np.full((3,2),label))
                for endpoint in (0,2):
                    history, relation = ledger["read_local"](ledger["all_snapshots"](new)[endpoint])
                    assert history == label and relation == label^(left & right)
                    ports = ledger["probe_outputs"](relation,endpoint//2)
                    assert ports[relation]==endpoint//2 and ports[1-relation]==-1
                cross_checked += 1
    assert cross_checked == 80
    archive_ledger = ledger["verify"]()
    bits = {"initial_agreement":8,
            "pre_commit_snapshot":archive_ledger["bit_hops_for_one_all_site_snapshot"],
            "grants":archive_ledger["bit_hops_for_both_endpoint_grants"],
            "post_commit_snapshot":archive_ledger["bit_hops_for_one_all_site_snapshot"]}
    rows = {}
    for lam, arr in rates.items():
        _, px, py = arr.sum(axis=0)
        d = px+py
        same(d,4/9)
        prob = px/d
        stress = frozen["rows"][str(lam)]["oblique_difference_over_gap_before_after"][1]
        inferred_p = (1+3*energy*gap*stress/(2*p*p*d))/2
        same(round(inferred_p,8),round(prob,8))
        h = entropy(prob)
        rows[str(lam)] = {"conditional_x":tidy(prob),"history_nats":tidy(h),
                          "history_only_joint_reset_free_energy_over_gap":tidy(h/beta_gap),
                          "excess_three_disconnected_resets_over_gap":tidy(2*h/beta_gap)}
    ambiguous = (zhi-zlo)/2
    time = {}
    for s in CFG["excitation_survival_given_loaded"]:
        keep = 1-(1-s)*ambiguous
        time[str(s)] = {"per_loaded_end_at_least":tidy(keep),
                        "both_loaded_independent_at_least":tidy(keep**2),
                        "both_loaded_arbitrary_correlation_at_least":tidy(max(0,2*keep-1)),
                        "all_trials_unit_loading_independent_at_least":tidy(4/9*keep**2)}
    return {"excited_mass":tidy(resonance),"decay_rest_frame_momentum":tidy(qstar),
            "exact_ambiguity_kinetic_upper":tidy(kcross),"lab_kinetic_upper":tidy(kmax),
            "energy_marginal_fraction_in_intersection_range":tidy(kcross/kmax),
            "angular_band_and_mean":colors,"conditional_handover":time,
            "thermodynamics":rows,"joint_recoil_fault_grant_cases":cross_checked,
            "independent_original_ledger_cases":archive_ledger["complete_single_fault_and_two_grant_cases"],
            "declared_protocol_bit_hops":bits,"declared_total_bit_hops":sum(bits.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        if result != json.loads(OUT.read_bytes()):
            raise ValueError("Round 1846 stored results differ")
        print("1846 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
