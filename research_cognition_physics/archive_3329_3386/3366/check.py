"""Reproduce the two-material gap test and the proposed finite-momentum tests."""
import argparse
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parent


def mass_ratios(edges):
    # Iterate I + adjacency, which has a simple largest positive eigenvalue.
    values = [1.0] * 8
    for _ in range(600):
        nxt = values.copy()
        for left, right in edges:
            nxt[left] += values[right]
            nxt[right] += values[left]
        values = [v / min(nxt) for v in nxt]
    adj = [0.0] * 8
    for left, right in edges:
        adj[left] += values[right]
        adj[right] += values[left]
    assert max(abs(a/v - 2*math.cos(math.pi/30)) for a, v in zip(adj, values)) < 1e-12
    ratios = sorted(values)
    for i, angle in enumerate([2*math.pi/3, 2*math.pi/5, math.pi/15]):
        assert abs(ratios[i] - 2*math.cos(angle/2)) < 1e-12
    return ratios


def fit_uniform_error(observed, ratios):
    # The positive one-scale intervals overlap at first contact of two bounds.
    worst, pair = max(((f*b-g*a)/(a+b), [i+1,j+1])
                      for i,(f,a) in enumerate(zip(observed, ratios))
                      for j,(g,b) in enumerate(zip(observed, ratios)))
    lo = max((f-worst)/a for f,a in zip(observed, ratios))
    hi = min((f+worst)/a for f,a in zip(observed, ratios))
    assert abs(hi-lo) < 1e-12
    return {"scale": (lo+hi)/2, "minimum_maximum_error":worst, "limiting_pair":pair}


def two_body_edge(gaps, gamma, q):
    a,b = gaps
    lo,hi = 0.0,q
    for _ in range(85):
        mid = (lo+hi)/2
        if mid / math.hypot(a,gamma*mid) > (q-mid) / math.hypot(b,gamma*(q-mid)):
            hi = mid
        else:
            lo = mid
    p = (lo+hi)/2
    total = math.hypot(a,gamma*p) + math.hypot(b,gamma*(q-p))
    assert abs(total - math.hypot(a+b,gamma*q)) < 1e-12
    assert abs(p-q*a/(a+b)) < 1e-12
    return [p,q-p,total]


def finite_momentum(gaps, gamma, q_bins, alpha):
    factors = [1-alpha,1+alpha,1.0]
    assert abs(sum(factors)/len(factors) - 1) < 1e-12
    rows = []
    for q in q_bins:
        common = [math.hypot(d, gamma*q) for d in gaps]
        split = [math.hypot(d, gamma*q*math.sqrt(a)) for d,a in zip(gaps,factors)]
        vrel = [gamma*q/e for e in common]
        rows.append({"offset_rlu":q, "common_energies_meV":common,
                     "split_energies_meV":split, "group_velocity_over_common_v":vrel,
                     "two_body_12_partition_rlu_and_edge_meV":two_body_edge(gaps[:2],gamma,q)})
    def diff(key):
        v = [row[key][1]**2 - row[key][0]**2 for row in rows]
        return v[1]-v[0]
    signal = diff("split_energies_meV")
    assert abs(diff("common_energies_meV")) < 1e-12
    assert abs(signal-2*alpha*gamma**2*(q_bins[1]**2-q_bins[0]**2)) < 1e-12
    # Conservative equal absolute error for separating both predicted boxes.
    common_plus_split = sum(sum(row[key][:2]) for row in rows
                            for key in ("common_energies_meV","split_energies_meV"))
    e_limit = signal/(common_plus_split + math.sqrt(common_plus_split**2+8*signal))
    assert abs(2*common_plus_split*e_limit + 8*e_limit**2 - signal) < 1e-12
    return {"bins":rows, "common_double_difference_meV2":diff("common_energies_meV"),
            "split_double_difference_meV2":signal, "sufficient_peak_error_below_meV":e_limit}


def compute(data):
    ratios = mass_ratios(data["effective_E8_adjacency_edges"])
    ba = data["Ba_neutron"]
    out = {"gap_ratios":ratios, "Ba":{}}
    for device in ("IN12","LET"):
        row = ba[device]
        gaps = row["zone_center_meV"]
        forecast = [gaps[0]*r for r in ratios[:3]]
        p = data["holdout"]
        gamma = row["preprint_gamma_meV_per_rlu"]
        speed = 100*2*ba["projected_spacing_A_used_in_paper"]*gamma/(math.pi*data["hbar_meV_ps"])
        assert abs(speed-row["published_speed_m_s"]) < 1
        out["Ba"][device] = {"one_line_forecast_meV":forecast,
                             "obs_minus_forecast_meV":[x-y for x,y in zip(gaps,forecast)],
                             "rest_gap_21_squared_meV2":gaps[1]**2 - gaps[0]**2,
                             "range_scale_speed_m_s":speed,
                             "finite_momentum_predictions":finite_momentum(gaps,gamma,p["offsets_rlu"],p["opposite_squared_slope_fraction"])}
    let, in12 = ba["LET"], ba["IN12"]
    slet, sin12 = let["published_speed_m_s"], in12["published_speed_m_s"]
    wlet, win12 = let["speed_fit_width_m_s"], in12["speed_fit_width_m_s"]
    out["Ba"]["comparison_of_joint_fits"] = {"difference_m_s":slet-sin12,
          "relative_to_IN12":slet/sin12-1, "one_width_difference_box_m_s":[slet-sin12-wlet-win12,slet-sin12+wlet+win12],
          "width_multiple_if_independent":(slet-sin12)/math.hypot(wlet,win12)}
    o = data["CoNb_THz"]
    f = o["text_peak_THz"]
    pred = [f[0]*r for r in ratios[:len(f)]]
    width = o["printed_decimal_step_THz"]/2
    a = max((x-width)/r for x,r in zip(f,ratios))
    b = min((x+width)/r for x,r in zip(f,ratios))
    out["CoNb"] = {"forecast_THz":pred, "observed_minus_predicted_THz":[x-y for x,y in zip(f,pred)],
                   "minimax_THz":fit_uniform_error(f, ratios[:len(f)]),
                   "scale_lower_max_at_printed_halfstep":a,"scale_upper_min_at_printed_halfstep":b}
    assert a>b and out["CoNb"]["minimax_THz"]["minimum_maximum_error"]>width
    return out


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    if isinstance(obj,float):
        return round(obj,10) or 0.0
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(compute(json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))))
    path = BASE/"results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3366 results differ")
        print("3366 OK")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
