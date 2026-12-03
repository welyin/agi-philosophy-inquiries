"""Reconstruct the ensemble protocol using the published preparation table, without fitting a time trace."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
J = CFG["J_Hz"]
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
NB = np.diag([0, 1, 0, 1])
NA = np.diag([0, 0, 1, 1])
GENERATOR = math.pi*J*(np.kron(X, Y)-np.kron(Y, X))/2


def state(row):
    a, b, real, imag = row
    rho = np.diag([(1-a)*(1-b), (1-a)*b, a*(1-b), a*b]).astype(complex)
    rho[1, 2], rho[2, 1] = real+1j*imag, real-1j*imag
    return rho


def evolve(rho, ms):
    energy, vec = np.linalg.eigh(GENERATOR)
    unitary = (vec*np.exp(-1j*energy*ms/1000))@vec.conj().T
    return unitary@rho@unitary.conj().T


def q(row, ms):
    a, b, real, _ = row
    angle = math.pi*J*ms/1000
    return (a-b)*math.sin(angle)**2+real*math.sin(2*angle)


def turning(row):
    a, b, real, _ = row
    first_zero = math.atan2(-2*real, a-b)*1000/(math.pi*J)
    gain = (math.hypot(a-b,2*real)-(a-b))/2
    return first_zero/2, first_zero, gain


def corners(row):
    errors = CFG["printed_marginal_errors"]
    for signs in itertools.product([-1,1], repeat=4):
        yield [v+e*s for v, e, s in zip(row, errors, signs)]


def extent(v):
    v = list(v)
    return [min(v),max(v)]


def calc():
    data = CFG["printed_preparation_rows"]
    assert np.allclose((NA+NB)@GENERATOR,GENERATOR@(NA+NB))
    t_report = CFG["printed_time_summary_ms"]["correlation_minimum_approx"]
    rows = {}
    for name, row in data.items():
        rho = state(row)
        assert np.min(np.linalg.eigvalsh(rho)) >= -1e-12
        for ms in [0, .34, 1.05, 1.7, 2.1, 2.32, 4.2]:
            delta = evolve(rho, ms)-rho
            assert np.isclose(np.trace(delta@NB), q(row, ms))
            assert np.isclose(np.trace(delta@NA), -q(row, ms))
        rows[name] = {"Q_C_in_gaps_at_printed_minimum_time":q(row,t_report),
                      "conditional_input_box":extent(q(x,t_report) for x in corners(row)),
                      "initial_flux_per_second_in_gaps":2*math.pi*J*row[2]}
    row = data["correlated_pi"]
    a,b,real,imag = row
    rho = state(row)
    minimum, zero, gain = turning(row)
    after = evolve(rho,zero)
    assert np.allclose(after.diagonal(),rho.diagonal())
    assert np.isclose(after[1,2],-real+1j*imag)
    dist = sum(abs(np.linalg.eigvalsh(after-rho)))/2
    analyzer = 1000/(4*J)
    initial_read = np.trace(NB@evolve(rho,analyzer)).real
    final_read = np.trace(NB@evolve(after,analyzer)).real
    assert np.isclose(final_read-initial_read,dist)
    assert np.isclose(dist,-2*real)
    sector = np.array([rho[0,0].real,rho[1,1].real+rho[2,2].real,rho[3,3].real])
    visibility = CFG["record_contrast_example"]
    # Contrast here is the calibrated pointer overlap, after compensating its phase.
    modified = [a,b,visibility*real,visibility*imag]
    ms = CFG["proposed_timing_for_record_test_ms"]
    threshold = (a-b)*math.tan(math.pi*J*ms/1000)/(-2*real)
    assert np.isclose(q([a,b,threshold*real,threshold*imag],ms),0)
    late = CFG["printed_time_summary_ms"]["cumulative_sign_change_approx"]
    width = lambda v: extent( v(x) for x in corners(row))
    gap_pev = CFG["Planck_J_s"]*CFG["rotating_gap_Hz"]/CFG["joules_per_eV"]*1e12
    thermal_p = [1/(1+math.exp(gap_pev/kT)) for kT in CFG["final_article_correlated_temperatures_peV"]]
    return {"preparation_row_checks":rows,
            "effective_gap_peV":gap_pev,"ideal_minimum_ms":minimum,"ideal_zero_ms":zero,
            "ideal_zero_ms_using_main_article_temperatures":turning(thermal_p+[real,imag])[1],
            "peak_cold_loss_in_gaps":gain,"peak_cold_loss_peV":gain*gap_pev,
            "input_rectangle_minimum_ms":width(lambda x:turning(x)[0]),
            "input_rectangle_zero_ms":width(lambda x:turning(x)[1]),
            "input_rectangle_peak_loss_in_gaps":width(lambda x:turning(x)[2]),
            "absolute_time_residuals_ms":[minimum-t_report,zero-late],
            "mean_spacing_ms_not_a_timing_error_bar":CFG["last_time_ms"]/(CFG["sample_times_count"]-1),
            "at_net_zero_trace_distance":dist,"optimal_equal_prior_discrimination":(1+dist)/2,
            "analyzer_ms":analyzer,"two_analyzer_cold_occupancies":[initial_read,final_read],
            "frozen_nominal_zero_analyzer_difference_input_box":width(lambda x:q(x,zero+analyzer)-q(x,analyzer)),
            "total_sector_record_probabilities":list(sector),
            "full_purification_echo_if_total_sector_published":np.dot(sector,sector),
            "Q_C_at_2ms_record_overlap_1_or_example_or_0":[q(row,ms),q(modified,ms),q([a,b,0,0],ms)],
            "real_phase_corrected_record_overlap_threshold_at_2ms":threshold}


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    return round(float(obj),10) or 0.0


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    text=json.dumps(rounded(calc()),indent=2,sort_keys=True)+"\n"
    path=HERE/"results.json"
    if opts.check:
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(text)
    else:
        path.write_text(text,encoding="utf-8")
    print("2195 published NMR preparation PASS",hashlib.sha256(text.encode()).hexdigest()[:12])
