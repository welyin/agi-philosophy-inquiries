"""Exact separating functional for measured pump/readout windows; constructive relaxed fit."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def analyze(cfg):
    x = cfg["table_IV_MHz_per_microwatt"]
    selected = [cfg["mode_numbers"].index(n) for n in cfg["selected_modes"]]
    width = [Fraction(str(cfg[key])) for key in ("reported_relative_width_self", "reported_relative_width_cross")]
    scale = cfg["diagonal_scale"]
    denom = cfg["witness_denominator"]
    vector = [Fraction(z, denom) for z in cfg["vector_numerators"]]
    skew = cfg["skew_numerators"]
    values, increases = [], []
    for j, u in enumerate(selected):
        nominal, spread = Fraction(), Fraction()
        for i, t in enumerate(selected):
            assert skew[i][j] == -skew[j][i]
            b = Fraction(str(x[t][u])) / ((1 if i == j else 2) * scale[i] * scale[j])
            s = vector[i]*vector[j] + Fraction(skew[i][j],denom)
            nominal += b*s
            spread += b*abs(s)*width[int(i!=j)]
        assert nominal+spread < 0
        values.append(str(nominal+spread))
        increases.append(float(-nominal/spread))
    # Explicit nonnegative Gram realization with the same read/write convention.
    data = np.array(x)
    gains = np.array(cfg["feasible_pump_conversion"])
    profiles = np.array(cfg["feasible_factors"])
    assert np.all(profiles >= 0) and np.all(gains > 0)
    pred = (2-np.eye(len(x))) * (profiles @ profiles.T) * gains[None,:]
    errors = abs(pred/data-1) / (.14-.08*np.eye(len(x)))
    assert errors.max() < 1.08
    i, j = cfg["mode_numbers"].index(6), cfg["mode_numbers"].index(8)
    overlap_upper = (1.14/.94)*np.sqrt(data[i,j]*data[j,i]/(data[i,i]*data[j,j]))/2
    assert overlap_upper < .65
    return {"three_exact_column_upper_bounds": values, "upper_bounds_decimal":[float(Fraction(v)) for v in values],
            "maximum_common_inflation_at_this_separating_boundary":min(increases),
            "rank_two_maximum_printed_widths_used":round(float(errors.max()),8),
            "mode6_mode8_normalized_overlap_upper_single_width":round(float(overlap_upper),8),
            "scope":"Deterministic independent pointwise boxes; the source does not supply a joint likelihood."}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    path = HERE/"independent_results.json"
    result = analyze(json.loads((HERE/"independent_inputs.json").read_bytes()))
    if parser.parse_args().check:
        assert result == json.loads(path.read_bytes())
        print("3297 exact nine-cell separation and relaxed positive 49-cell witness verified")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n",encoding="utf8")
