"""Four address-match contacts, finite canonical trace, and a mechanical work/return test."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
BETA, GAP = CFG["beta_E0"], CFG["neutral_gap_E0"]


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-11, rtol=0)


def read_source():
    old = runpy.run_path(str(HERE / CFG["source_program"]))
    old_data = json.loads((HERE / CFG["source_results"]).read_text(encoding="utf-8"))
    omega = np.exp(2j*np.pi/3)
    indices = np.arange(3)
    fourier, _ = old["native_fourier"](omega**np.outer(indices, indices)/math.sqrt(3))
    bases = [np.eye(3)] + [old["signed_phases"](2*np.pi*j*indices**2/3)@fourier
                            for j in old["CFG"]["basis_chirps"]]
    effects = [old["match_effect"](u, u.conj()) for u in bases]
    phi = np.eye(3).ravel()/math.sqrt(3)
    singlet = np.outer(phi, phi)
    remainders = [m-singlet for m in effects]
    for i, a in enumerate(remainders):
        close(np.trace(a), 2)
        for j, b in enumerate(remainders):
            close(a@b, a if i==j else np.zeros_like(a))
    close(sum(effects), np.eye(9)+3*singlet)
    return effects, singlet, old_data["one_specified_tree_orientation_rate"]


def arm_coupling(operators):
    result = np.zeros((45,45), complex)
    for j, operator in enumerate(operators, 1):
        band = slice(9*j, 9*(j+1))
        result[band,:9] = operator
        result[:9,band] = operator.conj().T
    return result


def weights(splitting):
    energies = np.array([(GAP-splitting)/2, (GAP+splitting)/2, GAP, GAP, GAP])
    return np.exp(-BETA*energies)


def sector(g, gp, d):
    freq = math.sqrt(GAP**2+4*d*g**2)
    w = weights(freq)
    force = (2*d*g*gp/freq)*(w[0]-w[1])/sum(w)
    return freq, sum(w), force


def points():
    return [math.sqrt(freq**2-GAP**2)/2 for freq in CFG["octet_splittings_E0"]]


def odds_box(octet_freq):
    err = CFG["octet_splitting_error_E0"]
    low, high = octet_freq-err, octet_freq+err
    assert GAP <= low
    singlet = [math.sqrt(4*x*x-3*GAP**2) for x in (low,high)]
    # Each conditional partition function grows with its own bright splitting.
    return [sum(weights(singlet[0]))/(8*sum(weights(high))),
            sum(weights(singlet[1]))/(8*sum(weights(low)))]


def calculate():
    effects,p,root_rate = read_source()
    eye, octet = np.eye(9), np.eye(9)-p
    couplers = [arm_coupling(effects), arm_coupling([2*p+octet])]
    neutral_h = np.kron(np.diag([0,GAP,GAP,GAP,GAP]),eye)
    g0,g1 = points()
    r0,r1 = CFG["separations_L0"]
    gp = (g1-g0)/(r1-r0)
    rows = []
    for g in [g0,g1]:
        fs,zs,f_s = sector(g,gp,4)
        fo,zo,f_o = sector(g,gp,1)
        ps = zs/(zs+8*zo)
        accept = (1+3*ps)/4
        expected_e = sorted([(GAP-fs)/2,(GAP+fs)/2] +
                            [(GAP-fo)/2,(GAP+fo)/2]*8 + [GAP]*27)
        for v in couplers:
            eig, basis = np.linalg.eigh(neutral_h+g*v)
            close(eig, expected_e)
            gibbs = (basis*np.exp(-BETA*eig))@basis.conj().T
            gibbs /= np.trace(gibbs)
            code_state = np.trace(gibbs.reshape(5,9,5,9),axis1=0,axis2=2)
            close(code_state,ps*p+(1-ps)*octet/8)
            close(np.trace(code_state@sum(effects)/4),accept)
            for effect,force,prob in [(p,f_s,ps),(octet,f_o,1-ps)]:
                close(np.trace(gibbs@np.kron(np.eye(5),effect)@(-gp*v))/prob,force)
        bare_ratio = math.exp(BETA*(fs-fo)/2)/8
        rows.append({"g_E0":g,"singlet_splitting_E0":fs,"octet_splitting_E0":fo,
                     "thermal_singlet_probability":ps,"matched_addresses_probability":accept,
                     "singlet_force_E0_per_L0":f_s,"octet_force_E0_per_L0":f_o,
                     "lowest_branch_only_singlet_probability":bare_ratio/(1+bare_ratio)})

    nodes, weights_gl = np.polynomial.legendre.leggauss(12)
    direct = 0
    for node, weight in zip(nodes, weights_gl):
        g = (g0+g1+(g1-g0)*node)/2
        direct += weight*(sector(g,gp,4)[2]-sector(g,gp,1)[2])*(r1-r0)/2
    odds = [v["thermal_singlet_probability"]/(1-v["thermal_singlet_probability"]) for v in rows]
    work = math.log(odds[1]/odds[0])/BETA
    close(direct,work)
    b0,b1 = map(odds_box,CFG["octet_splittings_E0"])
    work_bounds = [math.log(b1[0]/b0[1])/BETA,math.log(b1[1]/b0[0])/BETA]
    assert work_bounds[1] < 0

    # Herald a known product address in the octet after a cyclic shift on the right.
    word = np.eye(9)[:,1]
    close(np.vdot(word,p@word),0)
    fractions = [np.vdot(word,m@word).real for m in effects]
    close(fractions,[0,1/3,1/3,1/3])
    initial = np.zeros(45,complex)
    initial[:9] = word
    tau = math.pi/CFG["octet_splittings_E0"][0]
    tests = []
    for j,v in enumerate(couplers):
        eig,basis = np.linalg.eigh(neutral_h+g0*v)
        state = ((basis*np.exp(-1j*tau*eig))@basis.conj().T@initial).reshape(5,9)
        excited = np.linalg.norm(state[1:])**2
        coincidence = np.linalg.norm(state[1:]@word)**2
        address_return = np.linalg.norm(state@word)**2
        close(excited,5/9)
        close(coincidence,[5/27,5/9][j])
        tests.append({"mediator_excited":excited,"excited_and_original_two_addresses":coincidence,
                      "original_addresses_without_arm_read":address_return,
                      "excited_and_original_per_ready_root":root_rate*coincidence/3})
    # First-order product formula for the clamped, controlled time evolution.
    # Norms of the four [D,V_i] and six [V_i,V_j] commutators are exact here.
    parts = [neutral_h]
    for i,m in enumerate(effects):
        parts.append(g0*arm_coupling([np.zeros_like(p)]*i+[m]))
    commutators = sum(np.linalg.norm(a@b-b@a,2)
                      for i,a in enumerate(parts) for b in parts[i+1:])
    close(commutators,4*GAP*g0+6*g0**2)
    digital_error = tau**2*commutators/(2*CFG["digital_segments_for_clamped_pulse_only"])
    return {"round":2058,"rows_in_order_of_separation":rows,"registered_beta_E0":BETA,
            "differential_force_integral_E0":direct,"thermal_odds_energy_difference_E0":work,
            "work_outer_interval_for_spectral_errors_E0":work_bounds,
            "heralded_product_rate_per_ready_root":root_rate/3,"product_sector_weights":fractions,
            "pulse_duration_hbar_over_E0":tau,"clamped_digital_unitary_error_bound":digital_error,
            "bare_energy_in_arm_and_work_to_open_contact_E0":GAP*tests[0]["mediator_excited"],
            "four_named_then_shared_arm":tests}


def round_result(obj):
    if isinstance(obj, (float,np.floating)):
        return round(float(obj),10) or 0.
    if isinstance(obj, list):
        return [round_result(v) for v in obj]
    if isinstance(obj, dict):
        return {key:round_result(v) for key,v in obj.items()}
    return obj


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(round_result(calculate()),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes())==json.loads(raw)
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
