"""Replay same-sweep charge constraints and a two-port heat holdout."""
import argparse
import hashlib
import importlib.util
import json
import math
import statistics as st
import sys
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
HISTORY_STAGE = STAGE.parent / "archive_2241_2267"
E = 1.602176634e-19
sys.dont_write_bytecode = True


def load_thermometry():
    spec = importlib.util.spec_from_file_location("turnstile_2252", HISTORY_STAGE / "2252/check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def odd_currents(scans, frequency):
    return [st.mean(s["observations"][-1-i][0] - s["observations"][i][0]
                    for s in scans) * 1e-11 / (2 * E * frequency * 1e6)
            for i in range(6)]


def raw_ratios(scans, slopes, bath):
    ratios = []
    for i in range(12):
        tb = bath(st.mean(s["observations"][i][3] for s in scans))
        heat = []
        for side in range(2):
            t = st.mean(bath(s["base_first_ohm"]) + slopes[side] *
                        (s["observations"][i][side+1] - s["offsets_ADC_V"][side])/10000
                        for s in scans)
            heat.append(t**5 - tb**5)
        assert min(heat) > 0
        ratios.append(heat[1]/heat[0])
    return ratios


def radius(currents, cap=2, meter=1):
    # Magnitude of the odd current divided by maximum forward count per period.
    j = [2 * meter * abs(v)/cap for v in currents]
    if max(j) > 1:
        raise ValueError("observed current alone exceeds activity cap")
    if min(j) <= 0.5:
        return math.inf
    return st.mean(math.atanh(2 * (1-v)) for v in j)


def compare(j, ratios, meter=1, cap=2):
    centers = [st.mean(map(math.log, r)) for r in ratios]
    widths = [radius(row, cap=cap, meter=meter) for row in j]
    train, hold = centers
    total = sum(widths)
    return dict(geometric_heat_ratios=[math.exp(v) for v in centers],
                odd_charge_mean_per_e=[st.mean(v) * meter for v in j],
                log_halfwidth=widths,
                constant_relative_g_intervals=[[math.exp(c-w), math.exp(c+w)]
                                               for c, w in zip(centers, widths)],
                heldout_ratio_range=[math.exp(train-total), math.exp(train+total)],
                log_gap=hold-train-total,
                minimum_relative_contrast=math.exp(max(0, hold-train-total)))


def feasibility_threshold(j, ratios):
    # First cap whose allowed intervals touch, in the explicitly reduced experiment.
    low, high = 2*max(map(max, j)), 3.0
    for _ in range(80):
        mid = (low + high)/2
        if compare(j, ratios, cap=mid)["log_gap"] > 0:
            low = mid
        else:
            high = mid
    return high


def full_charge_budget(j, ratios, g):
    # Necessary and sufficient maximum mean number of single-charge events when
    # both heat ratios per voltage pair are specified and only odd current is used.
    caps = []
    for row, r in zip(j, ratios):
        for i, v in enumerate(row):
            abs_d = [abs((x-g)/(x+g)) for x in (r[i], r[-1-i])]
            caps.append(4*abs(v)/(2-sum(abs_d)))
    return max(caps)


def rowwise_certificate(currents, ratios):
    # Outside the data range every absolute imbalance increases in the same direction.
    lo, hi = min(map(math.log,ratios)), max(map(math.log,ratios))
    subdivisions = 8192
    step = (hi-lo)/subdivisions
    def residual(x):
        g = math.exp(x)
        return max(abs(j) - 1 + (abs((a-g)/(a+g))+abs((b-g)/(b+g)))/2
                   for j,a,b in zip(currents, ratios[:6], reversed(ratios[6:])))
    value, index = min((residual(lo+i*step),i) for i in range(subdivisions+1))
    # Each residual, hence their maximum, is 1/2-Lipschitz in log g.
    return dict(minimum_maximum_residual_interval=[value-step/4,value],
                best_sampled_gain=math.exp(lo+index*step))


def common_offset(scans, fs, ratios, g):
    # in pA: |I_i - o| <= cap * ef_i * (1-|d_i|)/2.
    settings = []
    for freq, repetitions, rs in zip(fs, scans, ratios):
        for i,r in enumerate(rs):
            amp = st.mean(s["observations"][i][0] for s in repetitions)*10
            width_per_event = E*freq*1e18*(1-abs((r-g)/(r+g)))/2
            settings.append((amp,width_per_event))
    cap = max(abs(a-b)/(u+v) for a,u in settings for b,v in settings)
    lower = max(a-cap*u for a,u in settings)
    upper = min(a+cap*u for a,u in settings)
    assert abs(upper-lower) < 1e-9
    return dict(assumed_g=g, minimum_cap=cap, common_offset_pA=(lower+upper)/2)


def calculate(d, old):
    tm = load_thermometry()
    grids = d["bias_indices_one_based"]
    fs = d["frequency_MHz"]
    rows = [old["publication_measured_rows"][idx-1] for idx in grids]
    assert fs == [60,80] and grids == list(range(1,7)) + list(range(196,202))
    assert [round(row[0], 4) for row in rows] == d["bias_microV"]
    all_scans = [d["raw_scans"][str(f)] for f in fs]
    assert all([s["repeat"] for s in scans] == list(range(1,16)) for scans in all_scans)
    j = [odd_currents(scans, f) for scans,f in zip(all_scans,fs)]
    pub = [[r[old["frequency_MHz"].index(f)+1] for r in rows] for f in fs]
    baseline = compare(j, pub)
    point_residuals = [rowwise_certificate(k,r) for k,r in zip(j,pub)]
    cap = feasibility_threshold(j, pub)
    current_only_cap = 2 * max(map(max, j))
    reported = dict(
        signed_pair_abs_bias_uV=[abs(v) for v in d["bias_microV"][:6]],
        current_per_ef_by_frequency=j, same_window_published_ratios=pub,
        publication=baseline, individual_frequency_rowwise=point_residuals, sharp_min_cap_for_window_summaries=cap,
        common_current_gain_threshold_for_two_events=2/cap,
        maximum_odd_current_implied_cap_alone=current_only_cap,
        raw_calibration=[], ratio_diagnostic={})

    for window in [(0.115,0.180),(0.115,0.160),(0.120,0.170),(0.110,0.190)]:
        points = [q for q in old["calibration_rows"] if window[0] <= tm.bath(q[0]) <= window[1]]
        slopes = [tm.slope(points,side) for side in (1,2)]
        direct = [raw_ratios(s,slopes,tm.bath) for s in all_scans]
        cmp = compare(j,direct)
        report = dict(interval_K=window, kept=len(points), slopes_K_per_V=slopes,
                      geometric_heat_ratios=cmp["geometric_heat_ratios"],
                      log_gap=cmp["log_gap"],
                      maximum_pointwise_ratio_discrepancy_from_publication=max(
                          abs(x-y) for rr,ss in zip(direct,pub) for x,y in zip(rr,ss)))
        if window == (0.115,0.180):
            jack = []
            for excluded in range(15):
                subset = [s[:excluded]+s[excluded+1:] for s in all_scans]
                j_sub = [odd_currents(s,f) for s,f in zip(subset, fs)]
                ratios_sub = [raw_ratios(s,slopes,tm.bath) for s in subset]
                jack.append(compare(j_sub,ratios_sub)["log_gap"])
            report["leave_one_repetition_index_out_log_gap_range"] = [min(jack), max(jack)]
            report["paired_block_jackknife_SE_log_gap"] = math.sqrt(
                14/15*sum((x-st.mean(jack))**2 for x in jack))
        reported["raw_calibration"].append(report)

    # Verify constructive extremizers of the log-radius inequality for every pair.
    for row in j:
        marks = []
        for v in row:
            signed = (2*v-1, -1)
            # At +V send every unpaired return to R, at -V all cycles cross L,R.
            charges = (1-signed[0], signed[0], 1.0)
            assert min(charges) >= 0 and abs((signed[0]-signed[1])/2-v) < 1e-12
            rr = (2-signed[0])/signed[0]
            marks.extend([math.log(rr),0.0])
        assert abs(st.mean(marks)-radius(row)) < 1e-12
    # Independent and reproducible feasible construction for all original rows at g=1.
    reported["ratio_diagnostic"]["all_published_rows_cap_at_g1"] = full_charge_budget(j,pub,1.)
    reported["ratio_diagnostic"]["raw_absolute_currents_with_one_common_offset"] = common_offset(
        all_scans, fs, pub, 1.)
    reported["ratio_diagnostic"]["relative_log_budget_if_both_windows_can_shift"] = baseline["log_gap"]/2
    reported["nominal_april_gain_if_transferred_to_march"] = dict(
        factor=1.0026, minimum_cap_for_reduced_data=cap*1.0026,
        electrical_only_cap=current_only_cap*1.0026)
    ed = d["april_table"]["rows"]
    reported["april_positive_320_reported_I_over_ef_all_four"] = ed[-1][1:]
    zero = old["publication_measured_rows"][100][5:]
    freq = old["frequency_MHz"]
    hf = [zero[0]+(zero[1]-zero[0])*(f**(2/3)-freq[0]**(2/3))/
          (freq[1]**(2/3)-freq[0]**(2/3)) for f in freq[2:]]
    reported["zero_bias_low_frequency_sanity_only"] = dict(observed=zero, predicted_80_160=hf)
    assert baseline["heldout_ratio_range"][1] < baseline["geometric_heat_ratios"][1]
    assert cap > 2 > current_only_cap
    return reported


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [rounded(item) for item in x]
    return round(x,11) if isinstance(x,float) else x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--archive",type=Path,help="verify the author ZIP and original members")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_bytes())
    for name, expected in data["dependent_history"].items():
        assert hashlib.sha256((HISTORY_STAGE/name).read_bytes()).hexdigest() == expected
    if args.archive:
        assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == data["archive_sha256"]
        with zipfile.ZipFile(args.archive) as z:
            for name, expected in data["member_sha256"].items():
                assert hashlib.sha256(z.read(data["archive_member_prefix"]+name)).hexdigest() == expected
    old = json.loads((HISTORY_STAGE/"2252/inputs.json").read_bytes())
    payload = (json.dumps(rounded(calculate(data, old)),indent=2,allow_nan=False)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        if target.read_bytes() != payload:
            raise SystemExit("2302 result mismatch")
    else:
        target.write_bytes(payload)
    print("2302",hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
