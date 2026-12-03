"""Joint full-launch distribution of the registered cold receiver, null flux and tides."""
import argparse
import hashlib
import itertools
import json
from math import fsum, isclose, log, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
STATES = tuple(itertools.product((0,1), repeat=2))


def bernoulli(q, n):
    return q if n else 1-q


def check_pair_compensation():
    # Integer basis-state routing. For every accessible initial/final cold energy
    # require crossing = fixed baseline + actual net heat, in common Doppler units.
    solutions = []
    for a,b in itertools.product((0,1), repeat=2):
        offsets = {cold_i + (a,b)[cold_i] for cold_i in (0,1)}
        if len(offsets) == 1:
            solutions.append([a,b,offsets.pop()])
    assert solutions == [[1,0,1]]
    return solutions


def branch_statistics(probs, cold, hot, doppler, mu, k_gain):
    heat_tide = {x:{q:0.0 for q in (-1,0,1)} for x in ("parallel_x","parallel_y")}
    moments = {"heat":0., "tide_over_K":0., "product":0.,
               "null_full_over_gap":0., "hot1_out_minus_in":0., "hot2_out_minus_in":0.}
    for (x,y), pab in zip(STATES,probs):
        sign = 1 if x == y else -1
        for initial, a,b in itertools.product((0,1), repeat=3):
            prob = pab * bernoulli(cold,initial) * bernoulli(hot,a) * bernoulli(hot,b)
            after1, aout = (a,initial) if x else (initial,a)
            final,bout = (b,after1) if y else (after1,b)
            cash1 = a - aout
            cash2 = b - bout
            q = final-initial
            assert cash1 + cash2 == q and initial+a+b == final+aout+bout
            companion = 1 - initial
            full = doppler*(2*mu + final + companion)
            assert isclose(full - doppler*(2*mu + 1), doppler*q, abs_tol=1e-12)
            entry = "parallel_x" if sign == 1 else "parallel_y"
            heat_tide[entry][q] += prob
            moments["heat"] += prob*q
            moments["tide_over_K"] += prob*sign
            moments["product"] += prob*q*sign
            moments["null_full_over_gap"] += prob*full
            moments["hot1_out_minus_in"] -= prob*cash1
            moments["hot2_out_minus_in"] -= prob*cash2
    assert isclose(fsum(v for row in heat_tide.values() for v in row.values()),1,abs_tol=1e-10)
    for row in heat_tide.values():
        assert isclose(row[1] / row[-1], hot*(1-cold)/(cold*(1-hot)))
    p00,p01,p10,p11 = probs
    assert isclose(moments["heat"], (hot-cold)*(1-p00), abs_tol=1e-10)
    assert isclose(moments["product"], (hot-cold)*(p11-p01-p10), abs_tol=1e-10)
    assert abs(moments["heat"]+moments["hot1_out_minus_in"]+moments["hot2_out_minus_in"])<1e-12
    moments["connected_heat_tide_over_gap_K"] = moments["product"] - moments["heat"]*moments["tide_over_K"]
    moments["tide_s^-2"] = k_gain * moments["tide_over_K"]
    return {"joint_tide_heat_minus_zero_plus":{k:[v[q] for q in (-1,0,1)] for k,v in heat_tide.items()},
            "moments":moments}


def rounded(obj):
    if isinstance(obj,float):
        return float(format(obj,".10g"))
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    return obj


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    source = json.loads((HERE/cfg["receipt_and_gravity"]).read_text(encoding="utf-8"))
    gain = source["instruments"][0]["four_finite_baseline_gains_s^-2"][0]
    c,h = cfg["p_cold_one"],cfg["p_hot_one"]
    velocity = cfg["example_velocity_over_c"]
    doppler = (1-velocity)/sqrt(1-velocity**2)
    mu = cfg["example_ground_rest_energy_over_gap"]
    rows={}
    for name,probs in source["all_starts"]["tables_in_00_01_10_11_order"].items():
        # Rounded archive may differ from unit total at O(1e-10). Reconstruct p00
        # from the other three recorded probabilities, without conditioning on a hit.
        table = [1-fsum(probs[1:]), *probs[1:]]
        assert abs(table[0]-probs[0]) < 2e-10
        rows[name]=branch_statistics(table,c,h,doppler,mu,gain)
    def contrast(left,right):
        l,r = rows[left]["moments"],rows[right]["moments"]
        heat,tide = l["heat"]-r["heat"], l["tide_over_K"]-r["tide_over_K"]
        assert abs(tide+4*heat/(h-c))<2e-9
        return {"heat_over_gap":heat,"tide_over_K":tide,"tide_s^-2":gain*tide,
                "null_net_over_gap":l["null_full_over_gap"]-r["null_full_over_gap"],
                "heat_tide_product_over_gap_K":l["product"]-r["product"]}
    return {"round":2497,"thermal_ledger_per_trace":"Q_C = -dB1-dB2",
            "spectator_bit_by_cold_input_and_baseline":check_pair_compensation(),
            "temperature_parameters":{"beta_hot_gap":log((1-h)/h),"beta_cold_gap":log((1-c)/c),
                                     "conditional_positive_negative_jump_ratio":h*(1-c)/(c*(1-h))},
            "null_doppler":doppler,"null_fixed_baseline_over_gap":doppler*(2*mu+1),
            "rows":rows,"same_window_coarse_minus_fine":contrast("joint_at_0","joint_fully_logged"),
            "coarse_window_double_contrast":contrast("joint_at_0","joint_at_pi")}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result = (json.dumps(rounded(run()),ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if result != target.read_bytes():
            raise SystemExit("2497 results differ")
    else:
        target.write_bytes(result)
    print("2497",hashlib.sha256(result).hexdigest()[:12])


if __name__ == "__main__":
    main()
