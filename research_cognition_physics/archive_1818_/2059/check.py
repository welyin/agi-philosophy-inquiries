"""Closed-source recoil on a single point and a rigid pair; exact elastic channels."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def close(actual, expected, atol=3e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def number(value):
    return round(float(value), 10) or 0.0


def single(gamma):
    transmission = 1/(1+1j*gamma)
    return -1j*gamma*transmission, transmission


def boundary_solution(gamma, phase):
    # Propagate (psi, psi'/k) across point, free interval, and point.
    jump = np.array([[1., 0.], [2*gamma, 1.]])
    c, s = math.cos(phase), math.sin(phase)
    transfer = jump @ np.array([[c, s], [-s, c]]) @ jump
    incident = np.array([1., 1j])
    outgoing = cmath.exp(1j*phase)*incident
    reflected = incident.conj()
    r, t = np.linalg.solve(np.column_stack((transfer @ reflected, -outgoing)),
                           -transfer @ incident)
    close(abs(r)**2+abs(t)**2, 1.)
    close(abs(t)**2, 1/(1+4*gamma**2*(c+gamma*s)**2))
    return r, t


def central_node(r):
    return 4*r/(1+3*r)


def jensen_gap(p, a, b):
    mean = p*a+(1-p)*b
    actual = central_node(mean) - p*central_node(a)-(1-p)*central_node(b)
    exact = 12*p*(1-p)*(a-b)**2 / ((1+3*mean)*(1+3*a)*(1+3*b))
    close(actual, exact)
    return actual


def joint(p, mirrored=False):
    singlet_response, octet_response = (0, 8/9) if mirrored else (8/9, 0)
    recoil = p*singlet_response+(1-p)*octet_response
    match = (1+3*p)/4
    both = p*singlet_response+(1-p)*octet_response/4
    return dict(recoil=number(recoil), match=number(match), recoil_and_match=number(both),
                recoil_and_miss=number(recoil-both))


def calculate():
    old = json.loads((HERE/CFG["source"]).read_text(encoding="utf-8"))
    hot = json.loads((HERE/CFG["thermal_source"]).read_text(encoding="utf-8"))
    close(old["accept_effect_eigenvalues"], [0.25]*8+[1.])
    masses = CFG["masses_over_m0"]
    source_mass = masses["source"]
    reduced = {key: source_mass*masses[key]/(source_mass+masses[key]) for key in ("monomer", "dimer")}
    d = math.pi*CFG["dimer_phase_at_vstar_over_pi"]/reduced["dimer"]
    rows = []
    for speed in CFG["speeds_over_vstar"]:
        phase = d*reduced["dimer"]*speed
        by_sector = {}
        for name, coupling in CFG["monomer_signed_contact_over_hbar_vstar"].items():
            gamma = coupling/speed
            r1, t1 = single(gamma)
            r2, t2 = boundary_solution(gamma, phase)
            close(t2, 1/((1+1j*gamma)**2+gamma**2*cmath.exp(2j*phase)))
            # Reassemble amplitudes from two elementary scatterers, with all internal returns.
            r_from_single = r1 + t1**2*r1*cmath.exp(2j*phase)/(1-r1**2*cmath.exp(2j*phase))
            close(r2, r_from_single)
            by_sector[name] = [number(abs(r1)**2), number(cmath.phase(t1)/math.pi), number(abs(r2)**2)]
        for name, mu in reduced.items():
            target_mass = masses[name]
            impulse = 2*mu*speed
            close(source_mass*speed**2/2,
                  (source_mass*speed-impulse)**2/(2*source_mass)+impulse**2/(2*target_mass))
        rows.append({"v": speed, "phase_over_pi": number(phase/math.pi),
                     "columns": "R_monomer, arg(t_monomer)/pi, R_dimer", "channels": by_sector})
    for g in np.linspace(-2.1, 2.9, 17):
        r, _ = single(g)
        close(abs(boundary_solution(g, math.pi)[0])**2, central_node(abs(r)**2))
    for p in np.linspace(0, 1, 9):
        for a, b in [(0, 1), (.5, .2), (.7, .91), (1/17, 1/17)]:
            assert jensen_gap(p, a, b) >= -1e-12
    # Joint probabilities on an arbitrary coherent input entangled with a spectator.
    rng = np.random.default_rng(2059)
    ket = rng.normal(size=(9, 4))+1j*rng.normal(size=(9, 4))
    ket /= np.linalg.norm(ket)
    phi = np.eye(3).ravel()/math.sqrt(3)
    singlet = np.outer(phi, phi)
    octet = np.eye(9)-singlet
    p = np.linalg.norm(singlet @ ket)**2
    effect = (np.eye(9)+3*singlet)/4
    for reverse in (False, True):
        s = -1 if reverse else 1
        rp, tp = boundary_solution(s, math.pi/4)
        rq, tq = boundary_solution(-s, math.pi/4)
        refl = (rp*singlet+rq*octet) @ ket
        trans = (tp*singlet+tq*octet) @ ket
        close(np.vdot(refl, effect @ refl).real, joint(p, reverse)["recoil_and_match"], 1e-9)
        close(np.vdot(refl, effect @ refl).real+np.vdot(trans, effect @ trans).real, (1+3*p)/4)
    dg = CFG["holdout_abs_gamma_error"]
    da = CFG["holdout_abs_phase_error_rad"]
    width = dg + (2+dg)*da
    u_lo = 2*(1-dg)*(math.sqrt(2)-width)
    u_hi = 2*(1+dg)*width
    good_min = u_lo**2/(1+u_lo**2)
    dark_max = u_hi**2/(1+u_hi**2)
    extra = CFG["max_total_probability_error_outside_model_or_gate"]
    thermal = []
    for row in hot["rows_in_order_of_separation"]:
        p = row["thermal_singlet_probability"]
        observed = row["matched_addresses_probability"]
        close((1+3*p)/4, observed, 1.2e-10)
        thermal.append(dict(double_contact=joint(p), co_presence_sign_reversal=joint(p, True)))
    pair = CFG["source_for_equal_marginal_competitor"]
    return {
        "round": 2059, "d_over_length_unit": number(d), "reduced_masses": reduced,
        "conditional_rows": rows,
        "per_reflected_dimer_at_vstar": {"transferred_momentum": 3., "target_kinetic_energy": 2.25,
                                        "target_outgoing_velocity": 1.5, "source_outgoing_velocity": .5},
        "thermal_rows_conditional_on_loaded_source_2058": thermal,
        "identical_marginals_joint_comparison": [joint(pair), joint(pair, True)],
        "per_original_ready_root_pure_singlet_and_reflected": number(
            old["one_specified_tree_orientation_rate"]*8/9),
        "jensen_gap_halfweight_a_half_b_fifth": number(jensen_gap(.5, .5, .2)),
        "pure_bright_R_lower_and_dark_R_upper": [number(good_min), number(dark_max)],
        "bright_lower_and_dark_upper_including_extra_error": [number(good_min-extra), number(dark_max+extra)]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    output = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if parser.parse_args().check:
        if path.read_bytes().replace(b"\r\n",b"\n") != output:
            raise SystemExit("stored two-body recoil results differ")
    else:
        path.write_bytes(output)
    print("2059 verified", hashlib.sha256(output).hexdigest()[:12])
