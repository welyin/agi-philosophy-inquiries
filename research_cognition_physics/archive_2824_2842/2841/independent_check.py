"""Reconstruct physical one-loop poles from the low boundary and integrate Wilson factors by quadrature."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
TAU = 2 * math.pi
SM = np.array([4.1, -19/6, -7])
SUSY = np.array([6.6, 1., -3.])
ADJOINT = np.array([0., 2., 3.])
COLOR = np.array([.4, 0., 1.])
WEAK15 = np.array([3.6, 4., 0.])
SIX = np.array([3.2, 0., 5.])
TENS = 7 - WEAK15 - SIX


def historical(number, name):
    path, = PROJECT.glob(f"archive_*/{number}/{name}")
    return json.loads(path.read_bytes())


def make_material():
    ew = historical(1369, "inputs.json")
    lattice = historical(1769, "inputs.json")
    ordinary = historical(1698, "results.json")["shared_witness"]
    marked = historical(1804, "results.json")
    low = 4*math.pi / np.array([ew[s][0] for s in ("g1_GUT", "g2", "g3")])**2
    start = ew["mu_ref_GeV"]
    low[2] = (1/lattice["strong_lattice_5f"]["ALPHA_2026"][0]
              + math.log(lattice["top_MS_matching_GeV"][0]/start)/(3*math.pi))
    soft = ordinary["soft_GeV"]
    fixed = [(soft, SUSY-SM)]
    for species, vector in (("colored", COLOR), ("weak", 1-COLOR)):
        for particles, fraction in (("fermions", 2/3), ("scalars", 1/3)):
            fixed.extend((m, fraction*vector) for m in ordinary[f"{species}_{particles}_GeV"])
    return (start, low, soft, fixed, marked)


def running(matter, r, f, k, y, order=14, with_gains=True):
    start, low, soft, fixed, _ = matter
    u, sextet = np.exp(y)
    stop = r*u
    new_mass = f*stop
    events = [*fixed, (1.e13, WEAK15), (sextet, SIX), (u, TENS),
              (u, COLOR), (u/r**2, ADJOINT), (new_mass, k*COLOR)]
    positions = np.log([m for m, _ in events])
    changes = np.array([v for _, v in events])

    def inverse(logmu):
        return (low - (SM*(logmu-math.log(start))
                + np.maximum(logmu-positions, 0.) @ changes)/TAU
                - (ADJOINT/(12*math.pi) if logmu >= math.log(soft) else 0.))

    endpoint = inverse(math.log(stop))
    if not with_gains:
        return np.diff(endpoint)
    boundaries = sorted({start, stop, *(m for m, _ in events if start < m < stop)})
    nodes, weights = np.polynomial.legendre.leggauss(order)
    total = np.zeros(2)
    for left, right in zip(boundaries, boundaries[1:]):
        width = math.log(right/left)
        origin = math.log(left)
        points = origin + .5*(1+nodes)*width
        exposures = .5*width/TAU * (weights @ np.array([1/inverse(p) for p in points]))
        gamma = (np.array([11/20, 9/4, 2]) if left < soft
                 else np.array([11/30, 1.5, 4/3]))
        exponent = gamma @ exposures
        total += [exponent, exponent + (.6 if left < soft else .4)*exposures[0]]
    gains = 1.25*np.exp(total)
    return u, sextet, endpoint, inverse(math.log(u)), gains


def solve(matter, r, f, k):
    # Solve the two independent low-to-X differences numerically. No closed-form
    # mass shifts from the primary implementation enter this solve.
    guess = np.log([1.4e15, 7e13])
    for _ in range(3):
        def mismatches(logs):
            return running(matter, r, f, k, logs, with_gains=False)
        step = 1.e-4*np.eye(2)
        jac = np.column_stack([(mismatches(guess+h)-mismatches(guess-h))/2.e-4 for h in step])
        guess -= np.linalg.solve(jac, mismatches(guess))
    u, six, endpoint, a_u, gains = running(matter, r, f, k, guess)
    coarse = running(matter, r, f, k, guess, order=8)[-1]
    assert np.ptp(endpoint) < 3.e-12 and np.max(np.abs(coarse-gains)) < 1.e-12
    g = math.sqrt(4*math.pi/np.mean(endpoint))
    marks = matter[-1]["marked_single_X_electron"]["delta_minus70"]["electron_duql_and_qque_modulus"]
    wl, wr = gains * marks * (g/(r*u))**2
    m, pi0, e = .93827208816, .1349768, .00051099895
    energy = (m*m+e*e-pi0*pi0)/(2*m)
    mom = math.sqrt(energy*energy-e*e)
    rho = e/energy
    normalization = energy*mom/(16*math.pi*m)*2.4e34*31557600/6.582119569e-25
    ceilings = []
    for errors in (0, 1):
        w0 = .159 + errors*(.015+.020+.025)
        w1 = .169 + errors*(.014+.018+.029)
        ceilings.append(normalization*(1+rho)*(w0+e*w1/m)**2*(wl*wl+wr*wr))
    # A complex scalar has Delta b=(1/15,0,1/6); conjugate particles are counted once.
    new_mass = f*r*u
    yuk = 1.e-22
    duration = math.pi*math.sqrt(99/2)/yuk
    width_upper = 12*yuk**2*new_mass/(16*math.pi)
    scalar = 2*yuk**2/new_mass**2
    scalar_amplitude_upper = math.sqrt(normalization*(1+rho))*(.199+e*.156/m)*scalar
    lower_gauge_amp = math.sqrt(normalization*(1-rho)*(wl*wl+wr*wr))*(.159-e*.169/m)
    old = matter[-1]["split"]["ALPHA"]["at_lower_end"]
    old_contact = old["r1"]["contact_scale_GeV"]
    transport = (old_contact*g*math.sqrt(gains[0])/(r*u))**4
    neutral = {name:rate*transport for name,rate in old["r1_rate_over_search_by_channel"].items()}
    return {"U_GeV":u, "M6_GeV":six, "X_GeV":r*u, "Mc_GeV":new_mass,
            "a_at_U":a_u.tolist(), "a_at_X":endpoint.tolist(), "g5":g, "A":gains.tolist(),
            "central_gauge_upper":ceilings[0], "quoted_box_gauge_upper":ceilings[1],
            "central_combined_lower":max(0.,lower_gauge_amp-scalar_amplitude_upper)**2,
            "boxed_combined_rate_upper":(math.sqrt(ceilings[1])+scalar_amplitude_upper)**2,
            "neutral_central_gauge_rates":neutral,
            "recorded_four_gate_distance_upper":4*width_upper*duration}


def calculate():
    matter = make_material()
    old = matter[-1]["split"]["ALPHA"]["at_lower_end"]
    anchor = solve(matter, 1, 1, 1)
    assert abs(anchor["U_GeV"]/old["poles_GeV"]["U"]-1) < 5.e-10
    assert abs(anchor["g5"]-old["r1"]["gX"]) < 1.e-10
    old_pair = [old["r1"][name] for name in ("duql_A","qque_A")]
    assert np.max(np.abs(np.array(anchor["A"])-old_pair)) < 5.e-9
    rows = {}
    for species, k in (("scalar", 1/6), ("pair", 1.)):
        for r in (1., 5., 5.5, 6.5):
            for f in (1., .01, 1.e-4, 1.e-6):
                row = solve(matter, r, f, k)
                rows[f"{species}_r{r:g}_f{f:g}"] = row
                assert abs(row["U_GeV"]/anchor["U_GeV"]*f**(k/43)-1) < 5.e-12
                assert abs(row["M6_GeV"]/anchor["M6_GeV"]*f**(8*k/43)-1) < 5.e-12
    split = solve(matter, 6.5, .5, 1)
    on = rows["pair_r6.5_f1"]
    above = solve(matter, 6.5, 2., 1)
    assert split["U_GeV"] < split["Mc_GeV"] < split["X_GeV"]
    assert abs(split["U_GeV"]/on["U_GeV"]-1) > .015
    assert np.ptp(on["a_at_U"]) > .1
    assert np.allclose(above["a_at_X"], on["a_at_X"], rtol=0, atol=1.e-12)
    pair = solve(matter, 6.5, .1, 1)
    scalar = rows["scalar_r6.5_f1e-06"]
    for name in ("U_GeV", "M6_GeV", "a_at_X"):
        assert np.allclose(pair[name], scalar[name], rtol=1.e-12, atol=1.e-12)
    relative_gains = np.array(scalar["A"])/pair["A"]-1
    assert min(relative_gains) > 1.e-5
    assert rows["pair_r5_f1"]["central_combined_lower"] > 1
    assert rows["pair_r5_f1e-06"]["boxed_combined_rate_upper"] < 1
    # 1804 sums squares over the complete unobserved neutrino flavor space;
    # an upper bound follows by inflating each contributing form factor's modulus.
    wp = historical(1520, "inputs.json")["pion_W0_GeV2"]
    wk = historical(1483, "inputs.json")["W0_GeV2"]
    forms = {"p_pi_plus":[wp], "n_pi_zero":[wp], "p_K_plus":[wk["us_d"],wk["ud_s"]],
             "n_K_zero":[wk["ds_u"],wk["ud_s"]]}
    boxed_neutral = {}
    for name, values in forms.items():
        inflation = max(1+sum(map(abs,v[1:]))/abs(v[0]) for v in values)
        gauge_amp = math.sqrt(scalar["neutral_central_gauge_rates"][name])
        boxed_neutral[name] = (inflation*gauge_amp+2.e-32)**2
    assert max(boxed_neutral.values()) < 1 and scalar["boxed_combined_rate_upper"] < 1
    return {"run_from_low_boundary":rows, "Mc_between_U_and_X":split, "Mc_above_X":above,
            "same_endpoint_pair_f_point_one":pair, "same_endpoint_scalar_f_one_e_minus_six":scalar,
            "scalar_r6p5_f1em6_neutral_hadronic_box_with_portal_upper": boxed_neutral,
            "relative_scalar_minus_pair_Wilson_gains":relative_gains.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    output = json.dumps(calculate(), indent=2, allow_nan=False)+"\n"
    if parser.parse_args().write:
        (HERE/"independent_results.json").write_text(output, encoding="utf-8")
    else:
        print(output, end="")
