"""Independent constraints on loss-only Bell distribution and two-qubit state consistency."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
p = json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf8"))


def calculate():
    eta = p["full_packet_survival"]
    f, df = p["reported_bell_overlap"]
    c, dc = p["reported_concurrence"]
    intervals = []
    for widths in (0, 1, 2):
        intervals.append({"reported_widths": widths,
                          "residual_2F_minus_1_minus_C_at_closest_endpoints":
                              2*(f-widths*df)-1-(c+widths*dc)})
    return {"fixed_half_upper":(1+math.sqrt(eta))**2/4,
            "optimal_emission_probability":eta/(1+eta), "all_split_upper":(1+eta)/2,
            "efficiency_needed_fixed_half_at_reported_center":(2*math.sqrt(f)-1)**2,
            "efficiency_needed_best_split_at_reported_center":2*f-1,
            "concurrence_lower_from_overlap_center":2*f-1, "endpoint_test":intervals,
            "feasible_input_for_passive_example":{"emission_fraction":.5,"eta":eta,
                 "bell_overlap":(1+math.sqrt(eta))**2/4,"concurrence":math.sqrt(eta)}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-14,rel_tol=2e-13)


if __name__ == "__main__":
    data=calculate()
    outfile=ROOT/"independent_results.json"
    if "--check" in sys.argv:
        assert same(data,json.loads(outfile.read_text(encoding="utf8")))
        print("Bell overlap bounds, peak efficiencies, and endpoint comparison verified.")
    else:
        outfile.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
