"""Verify bounded parity, finite holding time and the ordered binary-readout example."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path


def parity_upper(p_one, transmittance, bath_occupation):
    scale = 1 + 2*(1-transmittance)*bath_occupation
    base = 1 - 2*transmittance/scale
    return (1 - p_one + p_one*base)/scale


def time_bound_us(p, bath, lifetime):
    return max(0.0, lifetime*math.log(2*(p + bath)/(1+2*bath)))


def filter_word(word, prior, lifetime_us):
    # Explicit two-state, zero-excitation, cold-loss illustration; uses all trials.
    excited = prior
    probability = 1.0
    survival = math.exp(-12/lifetime_us)
    for outcome in word:
        excited *= survival
        like0, like1 = (.296, .653) if outcome == "e" else (.704, .347)
        norm = excited*like1 + (1-excited)*like0
        probability *= norm
        excited = excited * like1 / norm
    return {"probability_per_prepared_input": round(probability, 9),
            "posterior_one": round(excited, 9)}


def run(source):
    raw = source.read_bytes()
    assert hashlib.md5(raw).hexdigest() == "5b38eaa9bf784a792a9116e1df5616d2"
    rows = [list(map(float, row)) for row in list(csv.reader(io.StringIO(raw.decode())))[1:]
            if row and row[0]]
    assert len(rows) == 7
    assert all(row[4] <= row[3] <= row[5] for row in rows)
    lower = rows[6][4]
    bath = .0128
    # Direct independent single-input checks of thermal-attenuator generating function:
    # lambda=0 gives a thermal state's parity, lambda=1 the input state's parity.
    for p in (.1, lower, 1):
        assert math.isclose(parity_upper(p, 0, bath), 1/(1+2*bath))
        assert math.isclose(parity_upper(p, 1, bath), 1-2*p, abs_tol=1e-15)
    for lifetime in (649, 2070):
        time_limit = time_bound_us(lower, bath, lifetime)
        eta = math.exp(-time_limit/lifetime)
        assert abs(parity_upper(lower, eta, bath)) < 1e-14
    rate_off = 1/2070
    rate_measured = 1/649
    rate_extra = rate_measured - rate_off
    sample = {}
    for lifetime in (649, 2070):
        v = parity_upper(lower, math.exp(-500/lifetime), bath)
        sample[str(lifetime)] = {"parity_upper_500us": round(v, 8),
                                 "W0_upper_500us": round(2*v/math.pi, 8),
                                 "negative_guarantee_us_below": round(time_bound_us(lower,bath,lifetime), 5)}
    ordered = {word: filter_word(word, rows[6][3], 649) for word in ("eeeggg","gggeee")}
    assert ordered["gggeee"]["posterior_one"] > ordered["eeeggg"]["posterior_one"]
    return {
        "source_MD5": hashlib.md5(raw).hexdigest(),
        "rows_k_0_through_6": [{"k": int(row[0]), "measured_P1": row[3], "pointwise_lower95": row[4],
                                "upper_parity_from_lower": round(1-2*row[4], 6)} for row in rows],
        "three_port_input": {"mode_GHz": 3.277, "T_free_us": 2070, "T_monitored_us": 649,
                             "model_bath_n": bath, "one_quantum_J": 6.62607015e-34*3.277e9},
        "thermal_attenuator_conditional_forecast": sample,
        "rate_only_two_sink_example": {"intrinsic_fraction_under_monitoring": round(rate_off/rate_measured, 9),
                                       "excess_fraction": round(rate_extra/rate_measured, 9),
                                       "excess_hazard_times_12us": round(rate_extra*12, 9)},
        "two_state_order_holdout_after_six_e": ordered,
        "equal_rate_order_control_at_infinite_lifetime": {
            w: filter_word(w, rows[6][3], math.inf) for w in ordered}
    }


if __name__ == "__main__":
    home = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.source:
        source = args.source
    else:
        matches = list(home.rglob("*figure_3_data.csv"))
        source = matches[0] if matches else home.parents[2] / ".tmp/2385_figure_3_data.csv"
    payload = (json.dumps(run(source), indent=2) + "\n").encode()
    out = home / "independent_results.json"
    if args.check:
        assert out.read_bytes() == payload
    else:
        out.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
