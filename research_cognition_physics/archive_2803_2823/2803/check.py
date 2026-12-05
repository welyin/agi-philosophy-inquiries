"""Endpoint certificate for a thermal Ramsey receiver on the spatially separated KG pair."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    histories=json.loads((HERE/cfg["preparations"]).read_text(encoding="utf8"))["cases"]
    p=[case["flag"] for case in histories]
    contrasts=[(1-2*(x+cfg["preparation_error"]))*cfg["old_separation_lower"] for x in p]
    upper=cfg["alpha"]**2*131072/8
    radius=cfg["half_radius"]
    halfwidth=(cfg["window"][1]-cfg["window"][0])/2
    lower=cfg["alpha"]**2*math.cos(radius)**2*math.cos(math.sqrt(5)*halfwidth)**2/(48*math.pi**2)
    double=(2*abs(p[0]-p[1])-4*cfg["preparation_error"])*cfg["old_separation_lower"]-4*cfg["total_probability_error_each"]
    assert min(contrasts)>1.9e-5 and double>1.1e-6 and 0<lower<upper
    # Independent shapes of the temporal pulse cannot change the conservative low-band guarantee.
    diagnostics=[]
    for width in (halfwidth/4,halfwidth/2,halfwidth):
        for m in cfg["masses"]:
            freq=math.hypot(1.,m)
            sine=math.sin(freq*width)/(freq*width)
            assert sine**2 >= math.cos(freq*halfwidth)**2
            diagnostics.append(sine**2)
    return {"populations":p, "conditional_sign_contrast_lower_by_population":contrasts,
            "heldout_double_difference_after_all_probability_errors":double,
            "field_energy_gain_old_units":[lower,upper],
            "ramsey_first_rotation_energy_old":[(.5-x)*cfg["gap_old"] for x in p],
            "rectangular_switch_low_band_factor_checks":diagnostics}
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    d=run();path=HERE/"results.json"
    if parser.parse_args().write:path.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    else:
        stored=json.loads(path.read_text(encoding="utf8"))
        for k,v in d.items():np.testing.assert_allclose(v,stored[k],rtol=1e-10,atol=1e-14)
    print("2803: bounded local record, paid Ramsey rotations and finite field backreaction")
