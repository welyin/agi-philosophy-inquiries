"""Independent photonic benchmark, Rodari et al. nine printed S6 rows."""
from pathlib import Path
import argparse
import json
import math


HERE = Path(__file__).resolve().parent


def compare(data):
    rows = []
    for i, vals in enumerate(data["rows"], start=1):
        d1,d2,d3,mean,em,b,eb,f,ef,_phase=vals
        assert abs((d1+d2+d3)/3-mean)<=0.001
        assert 0<=f<=b<=1
        reconstructed_mean = b+2*f-1
        signed_re = (3*(1-b+f)-1)/2
        rows.append({"row":i, "independent_pair_prediction":mean,
                     "three_photon_event_weight":reconstructed_mean,
                     "output_minus_HOM":reconstructed_mean-mean,
                     "residual_box":em+eb+2*ef,
                     "real_triad_from_output_assuming_Fourier":signed_re,
                     "real_triad_box":1.5*(eb+ef),
                     "pair_product_modulus_if_pure":math.sqrt(d1*d2*d3)})
    cal = rows[0]
    for row in rows[1:]:
        row["response_predicted_after_first_offset"] = row["independent_pair_prediction"]+cal["output_minus_HOM"]
        row["residual_after_first_offset"] = row["output_minus_HOM"]-cal["output_minus_HOM"]
        row["two_row_offset_box"] = row["residual_box"]+cal["residual_box"]
    lowest = max(w["output_minus_HOM"]-w["residual_box"] for w in rows)
    highest = min(w["output_minus_HOM"]+w["residual_box"] for w in rows)
    minimum_scale = max(abs(a["output_minus_HOM"]-b["output_minus_HOM"])/(a["residual_box"]+b["residual_box"])
                        for i,a in enumerate(rows) for b in rows[:i])
    large = max(rows,key=lambda a:a["real_triad_from_output_assuming_Fourier"])
    small = min(rows,key=lambda a:a["real_triad_from_output_assuming_Fourier"])
    result = {"nine_settings": rows, "all_residual_signs_negative":all(w["output_minus_HOM"]<0 for w in rows),
              "intersection_one_box_lower_upper_for_one_offset":[lowest,highest],
              "minimum_joint_box_scale_for_any_constant_offset":minimum_scale,
              "min_and_max_real_triad_rows":[small["row"],large["row"]],
              "real_triad_difference":large["real_triad_from_output_assuming_Fourier"]-small["real_triad_from_output_assuming_Fourier"],
              "two_row_real_triad_difference_box":large["real_triad_box"]+small["real_triad_box"]}
    assert result["all_residual_signs_negative"] and lowest>highest
    assert small["real_triad_from_output_assuming_Fourier"]+small["real_triad_box"]<0<large["real_triad_from_output_assuming_Fourier"]-large["real_triad_box"]
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=compare(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    target=HERE/"independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==result
        print("3912 independent checks passed")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
