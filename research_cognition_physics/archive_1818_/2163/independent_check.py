"""Conditional timing-information bounds for a diamond Raman source (stdlib only)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = "a3f2f427a319c9cfc6d064870064044c38663e6f1bd3fdc5552bab7f481ecbdb"
# Each row is an author's 30-s acquisition. Include all four cross-coincidences,
# plus all four triple-click channels and the four-fold channel.
ROWS = {"-1.5708": [52,335,425,62,0,0,0,0,0],
        "4.7124": [38,272,384,31,0,0,0,0,0]}


def check_source(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE_SHA
    with ZipFile(path) as source:
        for phi, expected in ROWS.items():
            suffix = f"thA_1.5708_thB_{phi}_30s_0min_1acq-001-1.txt"
            names = [n for n in source.namelist() if n.endswith(suffix)]
            assert len(names) == 1
            values = list(map(int, source.read(names[0]).splitlines()[1].split()))
            assert values[5:9] + values[10:15] == expected


def tail(n, k, p):
    """P[Binomial(n,p) >= k], log-sum-exp for the small windows used here."""
    if p <= 0:
        return 0.
    if p >= 1:
        return 1.
    logs = [math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1)
            +j*math.log(p)+(n-j)*math.log1p(-p) for j in range(k,n+1)]
    mx = max(logs)
    return math.exp(mx) * math.fsum(math.exp(i-mx) for i in logs)


def cp_lower(n, k, alpha):
    lo, hi = 0., 1.
    for _ in range(54):
        mid = (lo+hi)/2
        if tail(n,k,mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def guess(c):
    return (1+math.sqrt(max(0.,1-c*c)))/2


def process(n, k, alpha):
    q = k/n
    qlo = cp_lower(n,k,alpha)
    return {"cross_clicks": n,"opposite_clicks": k, "q": q,
            "abs_E": 2*q-1, "point_guess_max": guess(2*q-1),
            "q_lower": qlo, "guess_max_at_q_lower":guess(max(0.,2*qlo-1)),
            "tail_under_q_at_most_point8": tail(n,k,.8)}


def compute():
    strata = {}
    for phase, counts in ROWS.items():
        assert not any(counts[4:])
        n = sum(counts[:4])
        k = counts[1]+counts[2]
        strata[phase] = process(n,k,.025)
    n = sum(row["cross_clicks"] for row in strata.values())
    k = sum(row["opposite_clicks"] for row in strata.values())
    weighted = math.fsum(row["cross_clicks"]*row["guess_max_at_q_lower"]
                         for row in strata.values())/n
    sensitivity = math.fsum(row["cross_clicks"] * guess(max(0.,
                      2*row["q_lower"]-1-2*math.sin(math.pi/360)))
                      for row in strata.values())/n
    ss = {}
    for label,s in [("center",2.360),("paper_lower",2.23)]:
        c = s/math.sqrt(2)-1
        d = math.sqrt(1-c*c)
        # e0 and e1 have overlap c. Their density-matrix difference has
        # eigenvalues +/-d (equal priors), in a 2D environment.
        assert abs((1-c*c)*(-d*d)-(c*d)**2 + d*d) < 1e-12
        ss[label] = {"S":s,"transverse_correlation_lower":c,
                     "time_guess_max":guess(c)}
    return {"authors_visibility_archive_sha256":ARCHIVE_SHA, "reported": {
                "frequency_THz":39.9,"energy_eV":4.135667696e-15*39.9e12,
                "E_L_separation_ns":3,"write_read_ps":.66,"S":2.360,"S_error":.025,
                "selected_S_lower":2.23,"paper_failure_probability":6e-7,
                "theta0_V":.93,"theta0_V_error":.01,"thetaPi_over2_V":.76,
                "read_transfer_order":.001},
            "CHSH_only_calibrated_bin_qubits":ss,
            "fit_center_guess_under_linear_qubit_fringe":guess(.76),
            "raw_selected_four_detector_counts_and_higher":ROWS,
            "each_block_alpha_point025":strata,
            "different_stationary_states_weighted_95_guess_upper":weighted,
            "same_but_one_degree_max_A_Bloch_axis_error":sensitivity,
            "pooled_iid_common_disagreement_95":process(n,k,.05),
            "vibrational_period_ps":1/39.9,
            "ninety_percent_time_guess_max_opposite":.8}


def stable(x):
    if isinstance(x,float):
        return float(format(x,".10g"))
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--archive", type=Path, help="optional author's RawData_Visibility.zip")
    args = parser.parse_args()
    if args.archive:
        check_source(args.archive)
    data=json.dumps(stable(compute()),indent=2,sort_keys=True)+"\n"
    dest=HERE/"independent_results.json"
    if args.check:
        if dest.read_text(encoding="utf-8") != data:
            raise SystemExit("independent results differ")
    else:
        dest.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
