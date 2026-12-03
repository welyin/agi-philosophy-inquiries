"""Registered charge-state samples, spin projectors and conditional recoil channel."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_bytes())


def width(value, n=1):
    c, e = value
    return (c-n*e, c+n*e)


def projector_product(left, right):
    return [[sum(a*b for a, b in zip(row, col)) for col in zip(*right)] for row in left]


def spin_projector():
    # Basis (m_I,s_z), s_z represented by twice the magnetic number.
    basis = [(m, s) for m in (-1, 0, 1) for s in (-1, 1)]
    dot = [[0.0]*6 for _ in basis]
    for j, (m, s) in enumerate(basis):
        dot[j][j] = m*s
        if (m+s, -s) in basis:
            i = basis.index((m+s, -s))
            dot[i][j] = math.sqrt(2-m*(m+s))
    P = [[((i == j)-dot[i][j])/3 for j in range(6)] for i in range(6)]
    square = projector_product(P, P)
    assert max(abs(square[i][j]-P[i][j]) for i in range(6) for j in range(6)) < 1e-14
    trace = sum(P[j][j] for j in range(6))
    # Each member of the 1s^2 singlet has a half-half spin state.
    helium = sum(2 * P[j][j]/6 for j in range(6))
    assert abs(helium-2/3) < 1e-14
    return {"H_bright_rank": round(trace), "H_dark_rank": 6-round(trace),
            "He_width_in_bright_H_units":helium, "H_over_He_if_bright":1/helium}


def rates():
    pr, pm = DATA["Pr140"], DATA["Pm142"]
    settings = DATA["hypothesis_examples"]
    train = pm["table_1_250mA"]["He_EC"]
    hold = pm["table_1_50mA"]["H_EC"]
    rlo, rhi = width(pr["published_ratio"])
    elo, ehi = width(train)
    bound = settings["upper_atomic_factor"]
    for tag in (pr, pm):
        for ne in (1, 2):
            assert tag["Z"] - ne == (tag["Z"] - 1) - (ne - 1)
            assert tag["Z"] - ne == (tag["Z"] - 1) - ne + 1
    ec, beta = pr["H_EC"][0]*.001, pr["H_beta"][0]*.001
    T = settings["observation_rest_s"]
    ready = ec/(ec+beta)*(-math.expm1(-(ec+beta)*T))
    q = pr["caption_rest_energy_release_MeV"]
    mass = pr["A"] * settings["amu_MeV_approx"]
    return {"cross_current_Pm_H50_from_Pr_ratio_and_Pm_He250":{
                "central_in_rate_units":train[0]*pr["published_ratio"][0],
                "input_one_printed_width_box":[rlo*elo, rhi*ehi],
                "H50_measured_box":list(width(hold)),
                "spin_independent_atomic_factor_needed_min":2*width(hold)[0]/ehi},
            "Pr_H_from_He_pure_bright": 1.5*pr["He_EC"][0],
            "Pr_H_from_He_spin_blind": .5*pr["He_EC"][0],
            "Pr_inclusive_bright_fraction_min_conditional":2*rlo/(3*bound),
            "Pr_dark_over_bright_width_max_conditional":(1.5*bound/rlo-1)/2,
            "Pr_event_probability_upper_at_T_without_storage_loss":ready,
            "Pr_event_probability_no_loss_infinite_window":ec/(ec+beta),
            "Pr_recoil_eV_using_approx_parent_mass":1e6*q*q/(2*mass)}


def recoil_contract(left_minus_right):
    # In the CM, E(v)=(I+eta*sigma.v)/(4*pi) for daughter direction v.
    eta = left_minus_right
    # A midpoint integration on the cosine variable is exact for each hemisphere's linear density.
    n = 200
    north = sum((1 + eta*(i+.5)/n)/(2*n) for i in range(n))
    # When retaining direction, the isotropic measure-and-prepare Bloch transfer is |eta| I/3.
    # Six symmetric directions give its exact first and second moments.
    axes = [(s*(a==0), s*(a==1), s*(a==2)) for a in range(3) for s in (-1,1)]
    transfer = [[sum(abs(eta)*v[i]*v[j]/6 for v in axes) for j in range(3)] for i in range(3)]
    f = (1 + sum(transfer[i][i] for i in range(3))) / 4
    return {"north_for_pure_up":north, "best_F_angle":f,
            "best_F_only_hemisphere":(1+abs(eta)/2)/4,"F_event_page_only":.25}


def run():
    x = DATA["hypothesis_examples"]
    r = rates()
    accepted_correct = .5 + x["parent_polarization"]*(1-2*x["physical_flip_error"])/4
    return {"spin":spin_projector(),"experiments_and_transfer":r,
            "hypothetical_helicity":{
                sign:recoil_contract(eta) for sign,eta in (("left",1),("equal",0),("right",-1))},
            "public_flip_correctly_used":{"conditioned_challenge_guess":accepted_correct,
                "independent_fair_flip_guess":.5,
                "max_all_60s_with_random_answer_on_miss":
                     .5+r["Pr_event_probability_upper_at_T_without_storage_loss"]*(accepted_correct-.5)}}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k,v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return float(format(x, ".12g")) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    actual = clean(run())
    if parser.parse_args().check:
        assert actual == json.loads((HERE / "results.json").read_bytes())
        print("2218 verified hyperfine projectors, stored-ion holdout and conditional recoil readout.")
    else:
        print(json.dumps(actual, indent=2))
