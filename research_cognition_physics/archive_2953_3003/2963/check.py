"""Directional thermal Hall transfer across distinct electronic devices and gate layouts."""
import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def comparison(value, width, prediction, pred_width):
    residual = value - prediction
    combined = width + pred_width
    return {"prediction":prediction, "observed":value, "residual":residual,
            "residual_box":[residual-combined, residual+combined],
            "extra_allowance_needed":max(abs(residual)-combined,0.)}


def run(cfg):
    half, upper = (cfg["tables"][key] for key in ("5/2","7/2"))
    first = half["xy"][0]
    second = upper["xy"][0]
    transfer = comparison(second[1],second[2],first[1]+1.,first[2])
    assert transfer["residual_box"][0]<=0<=transfer["residual_box"][1]
    fits = {}
    for name, dataset in cfg["tables"].items():
        high = dataset["xy"][0]
        hdown = dataset["down"][0]
        gated = {}
        for row, down in zip(dataset["xy"][1:],dataset["down"][1:]):
            # Within one device the common up-channel estimate cancels in all differences.
            xy = comparison(row[1],row[2],high[1]-(high[0]-row[0]),high[2])
            shared_up_free = comparison(down[1],down[2],hdown[1]-(hdown[0]-row[0]),hdown[2])
            gated[str(row[0])] = {"published_xy_rows":xy,"raw_down_difference":shared_up_free}
        fits[name] = gated
    # Test the stronger model with a constant increment per gate, independent of its value and the intercept.
    down = upper["down"]
    curvature = down[1][1]-2*down[2][1]+down[3][1]
    width = down[1][2]+2*down[2][2]+down[3][2]
    assert curvature > width
    k0 = math.pi**2*cfg["constants"]["k"]**2/(3*cfg["constants"]["h"])
    ex = cfg["new_comparison"]
    power = .5*k0*(ex["hot_K"]**2-ex["cold_K"]**2)*1e15
    return {"full_edge_difference_test":transfer,"within_device_gate_tests":fits,
            "7/2_down_second_difference_3_2_1":curvature, "sum_of_widths_on_difference":width,
            "minimum_gate_dependent_residual_any_affine_law_one_width":(curvature-width)/4,
            "half_unit_power_example_fW":.5*power, "one_unit_power_example_fW":power}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args=p.parse_args()
    data=run(json.loads((BASE/"inputs.json").read_bytes()))
    out=BASE/"results.json"
    if args.write:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        assert close(data,json.loads(out.read_bytes()))
        print("2963 directional edge data, independent extra-mode and gate-loss tests passed.")
