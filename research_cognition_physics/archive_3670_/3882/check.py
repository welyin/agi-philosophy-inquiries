"""Compute the conditional neutron selector prediction and exact alternative models."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def centre(rows):
    values = np.asarray(rows)[:, 0]
    return values / sum(values)


def vertices(rows):
    values, lower_width, upper_width = np.asarray(rows).T / 100
    low = np.maximum(0, values - lower_width)
    high = np.minimum(1, values + upper_width)
    corners = []
    for free in range(len(low)):
        rest = [j for j in range(len(low)) if j != free]
        for bits in itertools.product([0, 1], repeat=len(rest)):
            point = np.zeros(len(low))
            for j, bit in zip(rest, bits):
                point[j] = high[j] if bit else low[j]
            point[free] = 1 - point.sum()
            if low[free]-1e-12 <= point[free] <= high[free]+1e-12:
                corners.append(point)
    return np.unique(np.asarray(corners).round(12), axis=0)


def contrast(r, t):
    return r[1]*(1 - t) + r[3]*(1 - 1/t)


def envelope(four):
    pv = vertices(four["I"])
    rv = vertices(four["serial"])
    ts = pv[:, 3] / pv[:, 1]
    tmin, tmax = ts.min(), ts.max()
    options = []
    for r in rv:
        stationary = np.sqrt(r[3]/r[1])
        for t in [tmin, tmax, np.clip(stationary, tmin, tmax)]:
            options.append((contrast(r, t), t, r.tolist()))
    options.sort(key=lambda row: row[0])
    return {"t_range": [tmin,tmax],
            "fraction_min_and_max": [options[0][0], options[-1][0]],
            "witness_t_and_r": [options[0][1:], options[-1][1:]]}


def hidden_realizations(config, p, r, v_rows):
    v = np.array(config["V_normalized_common"])
    centre_v, width_minus, width_plus = np.array(v_rows).T / 100
    assert np.all(v >= centre_v-width_minus) and np.all(v <= centre_v+width_plus)
    h = config["mean_diagonal_sum"]
    q = np.array(config["raw_state_fractions"])
    w = np.array(config["class_weights"])
    assert np.allclose(q, 0.25) and np.allclose(w,0.5)
    # E[A_i B_i] = E[A_i]E[B_i]+dA_i*dB_i = h*r_i.
    cov = h*r-p*v
    da = np.array([config["free_a1_amplitude"], cov[1]/config["free_b2_amplitude"],
                   p[2],p[3]])
    db = cov/da
    alternatives = []
    for sign in [1, -1]:
        flip = np.array([1,1,1,sign])
        A = np.vstack((p+da*flip, p-da*flip))
        B = np.vstack((v+db*flip, v-db*flip))
        assert np.all(A>=-1e-12) and np.all(A<=1) and np.all(B>=-1e-12) and np.all(B<=1)
        prep, analyzer = q*(w@A), q*(w@B)
        zero = q*(w@(A*B))
        swapped = q*(w@(A*B[:, [0,3,2,1]]))
        assert np.allclose(prep/prep.sum(), p) and np.allclose(analyzer/analyzer.sum(),v)
        assert np.allclose(zero/zero.sum(),r)
        alternatives.append({"A_pass_by_class": A.tolist(), "B_pass_by_class": B.tolist(),
                             "I_total": prep.sum(), "V_total": analyzer.sum(),
                             "zero_total": zero.sum(), "swapped_total": swapped.sum(),
                             "contrast": 1-swapped.sum()/zero.sum()})
    return alternatives


def run(data):
    cal = data["spring_calibration"]
    four = cal["four"]
    p,v,r = (centre(four[key]) for key in ["I","V","serial"])
    assert abs(np.sum(np.array(four["serial"])[:,0])-100.1)<1e-10
    t = p[3]/p[1]
    c = contrast(r,t)
    z = p*v
    z /= z.sum()
    cflat = contrast(z,t)
    upper = (np.sqrt(r[1])-np.sqrt(r[3]))**2
    three_c = centre(cal["three"]["serial"])[1]
    holds = data["held_out"]
    obs = np.array(holds["contrast_percent"])/100
    assert np.isclose(c,(p[1]-p[3])*(r[1]/p[1]-r[3]/p[3]))
    alternatives = hidden_realizations(data["two_class_countermodels"],p,r,four["V"])
    assert 0.10 < alternatives[0]["contrast"] < 0.11 and 0.41 < alternatives[1]["contrast"] < 0.42
    return {"four_central":{"prep_ratio_p4_over_p2": t, "contrast": c,
                            "analyzer_relative_pass_4_over_2": r[3]/r[1]/t,
                            "max_over_p_with_same_r": upper,
                            "flat_input_single_product_normalized": z.tolist(),
                            "flat_input_single_product_contrast": cflat,
                            "joint_without_factorization_upper_for_observed_drop": r[1]+r[3]},
            "nominal_four_component_envelope": envelope(four),
            "three_truncated_both_ports_dark4": three_c,
            "measured_minus_central_four_percentage_points": ((obs-c)*100).tolist(),
            "countermodels": alternatives}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [rounded(v) for v in value]
    return round(float(value),9) if isinstance(value,(float,np.floating)) else value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    inputs=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    result=rounded(run(inputs))
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("3882 OK",result["four_central"]["contrast"],
          result["nominal_four_component_envelope"]["fraction_min_and_max"],
          [x["contrast"] for x in result["countermodels"]])
