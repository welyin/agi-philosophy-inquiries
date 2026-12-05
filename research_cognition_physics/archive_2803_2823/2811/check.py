"""Composition of the actual receipt instrument, the integer-source kick and the charged analyzer."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old,src,ref=[json.loads((HERE/cfg[key]).read_text(encoding="utf8")) for key in ("incoming","source","reference")]
    assert src["moduli"][0]==3 and ref["reference_max_rung"]==2
    theta=math.pi/3
    e=ref["drive_epsilon"]
    gamma=math.cos(math.pi/(2+ref["reference_max_rung"]))
    visibility=2*e*gamma*math.sin(theta)/(1+e*e)
    a,b=cfg["source_error"],cfg["reference_error"]
    cov_lower=(1-2*a)*visibility-2*b
    slope_lower=(1-2*a)*(visibility-2*b)
    field_gaps=old["conditional_sign_contrast_lower_by_population"]
    drift=cfg["possible_context_drift_per_probability"]
    gaps=[slope_lower*g-2*drift for g in field_gaps]
    assert cov_lower>.119 and min(gaps)>2e-6
    s=np.array([1.,-1.])
    transfer=(1+visibility*np.outer(s,s))/2
    for sign in (1,-1):
        source=(1+sign*np.outer(s,s))/2
        for prob in (0.,.1,.51,.99,1.):
            rho=np.array([prob,1-prob])
            joint=(transfer@source)*rho[None,:]
            assert abs(s@joint@s-sign*visibility)<1e-14
    return {"terminal_transfer_visibility":round(visibility,12),
            "two_receipt_signed_correlation_magnitude_lower":round(cov_lower,12),
            "separation_of_two_integer_preparations_with_one_modulo_label":round(2*cov_lower,12),
            "native_modulo_worst_correlation_error_lower":round(cov_lower,12),
            "conditional_transfer_slope_magnitude_lower":round(slope_lower,12),
            "terminal_field_contrast_lower_with_drift_by_history":[round(x,15) for x in gaps]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    out=HERE/"results.json"
    data=run()
    if parser.parse_args().write:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        assert data==json.loads(out.read_text(encoding="utf8"))
    print("2811: one receiver, three successive instruments")
