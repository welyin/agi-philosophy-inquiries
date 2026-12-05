"""Predict distinct null stress projections of the same recorded two-body release."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def contraction(legs, normal):
    length = math.sqrt(sum(x*x for x in normal))
    n = [x/length for x in normal]
    return sum((energy - sum(a*b for a,b in zip(cp,n)))**2 / energy for energy,cp in legs)


def run():
    read = lambda path: json.loads((HERE/path).read_text(encoding="utf8"))
    cfg = read("inputs.json")
    assert cfg["clock_weight_integral"] == 1, "the stored stress is normalized on the common shutter"
    old, arts = read(cfg["original_receipts"]), read(cfg["release"])
    thermal = read(cfg["thermal_records"])
    rows = []
    for trial, actual in zip(old["trials"], arts["trials"], strict=True):
        assert trial["trial"] == actual["trial"]
        incoming = trial["cargo_energy_after"]
        pc = cfg["c0"]*trial["momentum_after"]
        target = cfg["rest_target"]
        total = math.sqrt((incoming+target)**2-pc**2)
        gamma = (incoming+target)/total
        energy_b = gamma*target
        energy_a = total-energy_b
        impulse = pc*target/total
        assert abs(impulse-actual["cargo_out_Y_E_cpx_cpy"][2]) < 1e-10
        amplitude = impulse**2 * (1/energy_a+1/energy_b)
        def beams(axis):
            cp=[0.,0.,0.]
            cp[axis]=impulse
            return [(energy_a,cp),(energy_b,[-v for v in cp])]
        projections={}
        for name, normal in cfg["directions"].items():
            x, y = [contraction(beams(axis),normal) for axis in (0,1)]
            # Actual conditional probabilities come from the complete mechanical program.
            kept, erased = [x+(y-x)*arts["Y_probabilities"][mode]
                            for mode in ("keep_record","undo_all")]
            projections[name] = [kept,erased]
        spread=lambda i: projections['y'][i]-projections['x'][i]
        assert abs(spread(0))<1e-10 and abs(spread(1)-amplitude)<1e-10
        assert abs(projections['holdout'][1]-projections['holdout'][0]-.3*amplitude)<1e-10
        assert abs(projections['equal_components'][1]-projections['equal_components'][0])<1e-10
        rows.append({"trial":trial["trial"],"com_energy":total,"directional_contrast":amplitude,
                     "kept_and_undone":projections,
                     "thermal_history_double_difference_source_lower":
                         amplitude*thermal["readout_included_history_effect_lower"]})
    return {"round":2796,"units":"energy after integration on the common normalized window",
            "values": rows,"curvature_from_independent_screen_measured":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    data=run()
    out=HERE/"results.json"
    if parser.parse_args().write:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        assert json.loads(out.read_text(encoding="utf8"))==data
    print("2796: three recoil histories, five directions, a delayed thermal control and its null contrast")
