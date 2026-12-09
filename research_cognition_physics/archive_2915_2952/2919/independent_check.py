"""Trace all heat-cargo trajectories and integrate the two radial forces independently."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
R0, R1 = .125, .15
OMEGAS = (1., 1.5)
BETA_H, BETA_C = math.log(1.5)/2, math.log(9)/2
GM, THICK = 4.e-5, .02


def quad(f, lo, hi, n=20):
    x, w = np.polynomial.legendre.leggauss(n)
    return (hi-lo)/2 * math.fsum(float(weight)*f((hi+lo+(hi-lo)*v)/2)
                                 for v, weight in zip(x, w))


I1, I3 = (quad(lambda x: x**(-power), 1-THICK, 1+THICK)/(2*THICK)
          for power in (1, 3))


def levels(r, layout):
    e = GM*I3*layout/(5*r**3)*np.array([1., 1., -2.])
    w0, w1 = np.sqrt(1+e), np.sqrt(2.25+e)
    lapse = 1-GM*I1/r
    proper = 1.25+float(sum(w1-w0))/2
    overlap = float(np.prod(2*np.sqrt(w0*w1)/(w0+w1)))
    return e, (w0, w1), lapse, proper, overlap


def force_s(r, layout, s):
    # ON shell from matter, dropping constant rest mass in both layouts/labels.
    e, w, lapse, _, _ = levels(r, layout)
    internal = 1.25*s+sum(w[s])/2
    return -GM*I1/r**2*internal+3*lapse/(4*r)*sum(e/w[s])


def atom_probability(value, prob):
    return prob if value else 1-prob


def layout_tickets(layout):
    _, _, ni, ei, fi = levels(R0, layout)
    _, _, no, eo, fo = levels(R1, layout)
    p_h, p_c = (1/(1+math.exp(b*e)) for b, e in [(BETA_H, ei), (BETA_C, eo)])
    gi, go = ni*ei, no*eo
    # Independent mechanical ledger from integrating BOTH constituent force terms.
    works = [quad(lambda r: force_s(r, layout, s), R0, R1) for s in (0, 1)]
    assert abs(works[1]-works[0]-(gi-go)) < 1e-14
    table = np.zeros((3, 3))
    gross_hot = gross_cold = work = end_change = max_closure_error = 0.
    entropy_reservoirs = 0.
    histories = []
    for prev, hot, cold in itertools.product(range(2), repeat=3):
        chance = (atom_probability(prev, p_c)*atom_probability(hot, p_h)
                  *atom_probability(cold, p_c))
        x, y = hot-prev, cold-hot
        qh, qc = gi*x, go*y
        w = works[hot]-works[cold]
        du = gi*(cold-prev)
        table[x+1, y+1] += chance
        gross_hot += chance*qh
        gross_cold += chance*qc
        work += chance*w
        end_change += chance*du
        entropy_reservoirs -= chance*(BETA_H*ei*x+BETA_C*eo*y)
        max_closure_error = max(max_closure_error, abs(w+du-qh-qc))
        histories.append(dict(preceding_cold=prev, hot=hot, new_cold=cold, p=chance,
                              x=x, y=y, heat_i=qh, heat_o=qc, final_minus_initial=du,
                              independent_force_work=w))
    assert abs(sum(row["p"] for row in histories)-1) < 3e-15
    assert max_closure_error < 1e-14 and abs(end_change) < 1e-14
    assert abs(work-(p_h-p_c)*(gi-go)) < 2e-15
    assert table[0, 0] == table[2, 2] == 0 and entropy_reservoirs > 0
    return dict(proper_gaps=[ei, eo], station_gaps=[gi, go], ground_weights=[fi, fo],
                rates=[p_h, p_c], radial_integrals=works, heat_ticket_rows=table.tolist(),
                histories=histories, separate_reservoir_receipts=[gross_hot, gross_cold],
                radial_work=work, mean_endpoint=end_change, max_path_residual=max_closure_error,
                mean_reservoir_entropy=entropy_reservoirs)


def budgets(ground_weight, d_values):
    d, g, delta, areaerr = .995, 1.e-7, 2.e-14, 5.e-7
    v = g+delta/2
    longest_contact = (math.pi/2+areaerr)/(g*math.sqrt(ground_weight))
    side_amp = 2*v/d
    bad_low_amp = longest_contact*(g*side_amp+delta/2)+areaerr
    p_bad = side_amp**2+bad_low_amp**2
    prior_energy = 1.e-17
    prior_distance = math.sqrt(prior_energy/d)
    after_tail = prior_energy+4*v*v/d+4*v*prior_distance
    mass_inventory = 8.04  # independent illustrative bound on each leg, including active drivers
    outer_potential_change = GM*(1+THICK**2/3)*(R1**2-R0**2)/(5*10**3)
    n = 100000000
    # Two independent batches, family coverage >= .99. Only intrinsic ticket scatter.
    sampling = sum(abs(di)*math.sqrt(2*math.log(400)/n) for di in d_values)
    return dict(gate_strength=g, detuning_bound=delta, excess_energy_at_contact=prior_energy,
                slowest_proper_gate_time=longest_contact, separated_sideband_gap=d,
                projected_wrong_amplitude=bad_low_amp, sideband_amplitude=side_amp,
                ideal_ground_start_wrong_output=p_bad, two_contact_probability_allowance=2*(p_bad+prior_distance),
                one_contact_final_sideband_energy_bound=after_tail,
                two_leg_potential_change_at_r10=outer_potential_change,
                two_leg_work_bound_if_inventory_per_leg_le_8p04=2*mass_inventory*outer_potential_change,
                independent_runs_per_layout=n, two_layout_intrinsic_sampling_halfwidth=sampling)


def result():
    old=json.loads((HERE/"../2918/inputs.json").read_text(encoding="utf8"))
    assert old["radii"] == [R0,R1] and abs(old["G"]*old["shell_mass"]-GM) < 1e-18
    assert old["radial_fractional_half_thickness"] == THICK
    layouts = [layout_tickets(layout) for layout in (0,1)]
    weight = min(min(layout["ground_weights"]) for layout in layouts)
    differences = [layout["station_gaps"][0]-layout["station_gaps"][1] for layout in layouts]
    w = layouts[1]["radial_work"]-layouts[0]["radial_work"]
    assert 8.8e-7 < w < 8.95e-7 and all(d < 0 for d in differences)
    return dict(scope="model expectations; finite gate and conditional readout certificates",
                layouts=layouts, recovered_work_layout_difference=w,
                constant_occupation_approximation=.3*(differences[1]-differences[0]),
                matched_occupation_correction=w-.3*(differences[1]-differences[0]),
                budgets=budgets(weight, differences))


def compare(left, right):
    if isinstance(left, dict):
        return left.keys()==right.keys() and all(compare(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left)==len(right) and all(compare(a,b) for a,b in zip(left,right))
    if isinstance(left, float):
        return math.isclose(left,right,rel_tol=3e-11,abs_tol=3e-15)
    return left==right


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=result()
    out=HERE/"independent_results.json"
    if args.check:
        assert compare(values,json.loads(out.read_text(encoding="utf8")))
        print("PASS: all eight paths, source force, readout bounds and both layouts")
    else:
        out.write_text(json.dumps(values,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
