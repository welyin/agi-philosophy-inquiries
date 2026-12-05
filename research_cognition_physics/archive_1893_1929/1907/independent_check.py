"""Identical KG particles: labelled Fock transfers, classical metric null and frame test."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MODES = ((1,4),(-1,-4),(-1,4),(1,-4))
FAMILIES = tuple((n,n,3-n,3-n) for n in range(4))


def four_mode_contact():
    # Coefficient divided by g=lambda/(4 omega^2 V). 6/4!=1/4.
    matrix = np.zeros((4,4))
    for a,b,c,d in itertools.product(range(4), repeat=4):
        if any(MODES[a][i]+MODES[b][i] != MODES[c][i]+MODES[d][i] for i in (0,1)):
            continue
        for idx, initial in enumerate(FAMILIES):
            end = list(initial)
            coeff = 1
            for mode in (c,d):
                coeff *= end[mode]
                end[mode] -= 1
                if not coeff:
                    break
            if not coeff:
                continue
            for mode in (a,b):
                end[mode] += 1
                coeff *= end[mode]
            matrix[FAMILIES.index(tuple(end)),idx] += math.sqrt(coeff)/4
    assert np.max(abs(matrix-np.array(
        [[12,3,0,0],[3,14,4,0],[0,4,14,3],[0,0,3,12]]))) < 1e-12
    return matrix


def frame_quartic(xi, lam, mass_sq_over_planck_sq):
    # Three separate expansion terms from V, the Weyl denominator and field normalization.
    return lam + mass_sq_over_planck_sq*(24*xi - 4*(xi+6*xi**2))


def calculate():
    source = json.loads((HERE.parent/"1904/inputs.json").read_bytes())
    assert source["shear_end"] == 4 and source["additional_native_excitations"] == 6
    assert json.loads((HERE.parent/"../archive_1818_1854/1840/inputs.json").read_bytes())[
        "positive_masses_scalar_dirac"] == [1,3]
    weights = [Fraction(math.comb(3,n)**2,64) for n in range(4)]
    single_body = []
    for group in [(0,3),(1,2)]:
        single_body.append([sum(Fraction(FAMILIES[n][i],2) for n in group) for i in range(4)])
    assert single_body[0] == single_body[1] == [Fraction(3,2)]*4
    for state in FAMILIES:
        assert sum(state) == 6
        assert all(sum(n*k[i] for n,k in zip(state,MODES)) == 0 for i in (0,1))
    matrix = four_mode_contact()
    values, vec = np.linalg.eigh(matrix)
    dimensionless_time = .1
    trans = abs((vec*np.exp(-1j*values*dimensionless_time)) @ vec.T)**2
    assert np.max(abs(np.sum(trans,axis=0)-1)) < 1e-13
    pairs = []
    for n,end in ((3,2),(2,1)):
        p = float(trans[end,n])
        pairs.append({"start_n":n, "target_n":end,
                      "Born_weight_in_g_sq":int(round(matrix[end,n]**2)),
                      "finite_probability":round(p,10), "connected_click":round(p*(1-p),10)})
    # In a quadratic, transverse-momentum-conserving field, the two arms factor
    # for each fixed n, regardless of their individual beam splitter angles.
    vol = (2*math.pi)**3
    g_at_lambda_001 = .01/(4*18*vol)
    assert all(abs(float(4-frame_quartic(xi,lam,1))) < 1e-12
               for xi,lam in ((Fraction(0),Fraction(4)),(Fraction(1,6),Fraction(4,3))))
    # Independently sum first-derivative and improvement terms on the two
    # stationary low-shell branches, averaged over a finite x-aperture.
    half = math.pi/12
    sinc = math.sin(2*half)/(2*half)
    c = 6/(math.sqrt(2)*vol)
    rows = []
    for xi in (0,1/6):
        marks = []
        for sign in (1,-1):
            rho = c*(2+sign*(1+4*xi)*sinc)
            pressures = [c, c*sign*(1-4*xi)*sinc, c*sign*(1-4*xi)*sinc]
            marks.append(rho-sum(pressures))
        delta = marks[0]-marks[1]
        assert abs(delta - 2*c*sinc*(1+(3*xi-.5)*4)) < 1e-14
        rows.append({"xi":str(Fraction(xi).limit_denominator()),
                     "Mred_sq_delta_R_in_mass_units": round(delta,11)})
    return {"neutral_high_six_particle_energy": round(6*math.sqrt(18),9),
            "ordered_occupations": [list(v) for v in FAMILIES],
            "herald_probabilities": [str(p) for p in weights],
            "classes_empty_or_full_and_mixed": [str(weights[0]+weights[3]),str(weights[1]+weights[2])],
            "other_outcomes": str(1-sum(weights)),
            "common_one_body_diagonal": [str(t) for t in single_body[0]],
            "normal_ordered_quartic_matrix_in_g": np.rint(matrix).astype(int).tolist(),
            "interaction_time_in_inverse_abs_g": dimensionless_time,
            "illustrative_abs_lambda":.01, "time_at_registered_volume_and_lambda":round(.1/g_at_lambda_001,5),
            "actual_two_arm_occupations_in_closed_four_mode_contact":pairs,
            "two_frame_examples_in_units_m_sq_over_Mred_sq": [
                {"xi":"0","lambda":"4","lambda_effective":"4"},
                {"xi":"1/6","lambda":"4/3","lambda_effective":"4"}],
            "low_six_cos_or_sin_herald_each":str(Fraction(math.comb(6,3),64)),
            "held_out_independent_geometric_trace":rows, "aperture_sinc":round(sinc,11),
            "same_species_expansion_order":"tree, four external scalar legs about Minkowski vacuum"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    arg = cli.parse_args()
    result = calculate()
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    target = HERE/"independent_results.json"
    if arg.check:
        if result != json.loads(target.read_bytes()):
            raise SystemExit("Stored result mismatch")
    else:
        target.write_text(data,encoding="utf8")
    print(hashlib.sha256(data.encode()).hexdigest()[:12], "identical KG pair exchange and geometric holdout")
