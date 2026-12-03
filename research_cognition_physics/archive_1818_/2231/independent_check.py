"""Terminal counter-rotor discharge with a single energy level and a finite record."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAID = json.loads((HERE.parent / "2225/inputs.json").read_bytes())
MECHANICS = json.loads((HERE.parent / "2227/inputs.json").read_bytes())
KICKS = MECHANICS["recoil_steps_for_early_and_late"]
RESULTS = HERE / "independent_results.json"


def rounded(x):
    return round(float(x), 12) + 0.


def ket(j, load, material):
    out = np.zeros(20, complex)
    out[(j + 2)*4 + load*2 + material] = 1
    return out


def outer(a, b=None):
    return np.outer(a, (a if b is None else b).conj())


def modes(n, m):
    xp, xm = ket(1, n, m), ket(-1, n, m)
    return (xp + xm)/np.sqrt(2), (xp - xm)/np.sqrt(2)


H = np.diag([j*j+n for j in range(-2, 3) for n in range(2) for m in range(2)])
LOAD = np.diag([n for j in range(-2, 3) for n in range(2) for m in range(2)])


def resonant_transfer(edges):
    # A finite half Rabi period on mutually orthogonal source/target pairs.
    partial = sum(outer(target, source) for source, target in edges)
    p, q = partial.conj().T @ partial, partial @ partial.conj().T
    assert np.allclose(p @ q, 0) and np.allclose(p @ p, p) and np.allclose(q @ q, q)
    u = np.eye(20) - p - q - 1j*(partial + partial.conj().T)
    assert np.allclose(u.conj().T @ u, np.eye(20))
    assert np.allclose(u @ H, H @ u)
    return u


def check_storage():
    b, d = modes(0, 0)
    a, c = ket(0, 1, 0), ket(0, 1, 1)
    u = resonant_transfer([(b, a), (d, c)])
    matched = (np.kron(b, [1, 0]) + np.kron(d, [0, 1]))/np.sqrt(2)
    target = (np.kron(a, [1, 0]) + np.kron(c, [0, 1]))/np.sqrt(2)
    out = np.kron(u, np.eye(2)) @ matched
    assert np.allclose(out, -1j*target)
    rows = []
    for purity in [.5, .75, 1.]:
        rho = sum(weight * outer(ket(j, 0, m))/2
                  for m, weight in enumerate((purity, 1-purity)) for j in (-1, 1))
        final = u @ rho @ u.conj().T
        limit = np.linalg.eigvalsh(rho)[-2:].sum()
        success = np.trace(LOAD @ final).real
        assert np.isclose(success, limit) and np.isclose(success, purity)
        rows.append([purity, rounded(success)])
    return {"helper_max_eigenvalue_and_cold_charge_rate": rows,
            "cold_load_and_transferred_partner_joint_fidelity_for_pure_helper":
                rounded(abs(np.vdot(target, out))**2),
            "same_charged_populations_with_direction_measured_partner_Bell": .5}


def check_warm_load():
    # Couple only one angular harmonic and keep the auxiliary material frozen.
    u = resonant_transfer([(modes(0, m)[0], ket(0, 1, m)) for m in range(2)])
    boltzmann = Fraction(*PAID["gibbs_ratio_work"])
    p = boltzmann/(1+boltzmann)
    values = {}
    for label, b in [("bright", Fraction(1)), ("dephased", Fraction(1, 2)),
                     ("dark", Fraction(0))]:
        rho = np.zeros((20, 20), complex)
        for n, prob in ((0, 1-p), (1, p)):
            bright, dark = modes(n, 0)
            rho += float(prob) * (float(b)*outer(bright) + float(1-b)*outer(dark))
        after = u @ rho @ u.conj().T
        new = p + (1-p)*b
        assert np.isclose(np.trace(LOAD @ after).real, float(new))
        assert np.isclose(np.trace(H @ (after-rho)), 0)
        passive = min(new, 1-new)
        values[label] = {"initial_upper": str(p), "final_upper": str(new),
                         "load_energy_gain": str(new-p),
                         "extractable_by_full_inversion_if_advantageous": str(new-passive),
                         "passive_energy_change": str(passive-p)}
    return values


def gibbs(top, r):
    weights = [r**k for k in range(top+1)]
    return [w/sum(weights) for w in weights]


def source_account():
    levels = PAID["matter_levels"]
    pay = [levels["B_daughter"]-levels["A_daughter"], levels["B_parent"]-levels["A_parent"]]
    emit = [levels["A_parent"]-levels["A_daughter"], levels["B_parent"]-levels["B_daughter"]]
    endpoints = []
    for root in (0, 1):  # The middle thermal contact is disabled in this control.
        for sector in (0, 1):
            j, n, r = 0, 12, 0
            for role in (root, 1-root):
                jp = j+KICKS[role ^ sector]
                n -= pay[role]+jp*jp-j*j
                j, r = jp, r+emit[role]
                assert 0 <= n <= PAID["work_top"] and 0 <= r <= PAID["radiation_top"]
            endpoints.append([j, n, r])
    assert endpoints == [[1, 3, 14]]*4
    work = gibbs(PAID["work_top"], Fraction(*PAID["gibbs_ratio_work"]))
    rec = gibbs(PAID["radiation_top"], Fraction(*PAID["gibbs_ratio_radiation"]))
    # A third independent old-style ladder supplies the 0/1 thermal thermometer.
    rotor_weights = dict(MECHANICS["initial_rotor_weights"])
    p_zero = Fraction(rotor_weights[0], sum(rotor_weights.values()))
    fee = p_zero * work[12] * rec[0]
    ready = Fraction(1, 3)*fee*(work[0]+work[1])
    return {"end_j_work_radiation": endpoints[0], "inventory_j0_work12_receiver0_fraction": rounded(fee),
            "fresh_ladder_0_or_1_fraction": rounded(work[0]+work[1]),
            "all_three_source_selections_for_warm_control_fraction": rounded(ready),
            "full_source_real_upjump_bright_dephased": [rounded(ready*5/9), rounded(ready*5/18)],
            "independent_additional_eight_leaf_pure_helper_success_if_requested": "1/3"}


def run():
    squeezing, width = 1.9, .3
    off_max, off_width = .67, .07
    return {"stored_work": check_storage(), "finite_warm_load_in_quanta": check_warm_load(),
            "all_source_denominator": source_account(),
            "calcium_18_microseconds":
                {"on_squeezing_work_quanta": [squeezing, width],
                 "off_total_work_quanta": [off_max, off_width],
                 "off_total_energy_quanta": [2.1, .3],
                 "on_minus_off_centered_extractable_lower_bounds_at_0_1_2_widths":
                     [rounded(squeezing-off_max-i*(width+off_width)) for i in range(3)]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    wire = json.dumps(run(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if RESULTS.read_text(encoding="utf-8") != wire:
            raise SystemExit("2231 independent results mismatch")
    else:
        RESULTS.write_bytes(wire.encode())
    print("2231 independent", hashlib.sha256(wire.encode()).hexdigest()[:12])
