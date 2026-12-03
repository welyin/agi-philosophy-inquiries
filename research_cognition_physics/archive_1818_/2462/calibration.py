"""Propagate separately measured source weights and a possible background drift."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def calculate():
    params=json.loads((HERE/"inputs.json").read_bytes())
    source=json.loads((HERE/params["source"]).read_bytes())
    evidence=json.loads((HERE/params["source"]).with_name("results.json").read_bytes())
    factor=params["lever_ratio"]
    # The registered printed absolute error has been rounded. Enlarge it.
    err=evidence["max_error_per_calibrated_weight"]+1e-12
    route=[(factor*w/e,factor*err/e+1e-13)
           for w,e in zip(evidence["calibrated_weights"],source["calibration_energy"])]
    denom=2*(params["aperture_radius"]**2+source["core_offset"]**2)**2
    central=math.prod(w for w,_ in route)/denom
    low=math.prod(w-e for w,e in route)/denom
    high=math.prod(w+e for w,e in route)/denom
    chosen=params["lever_ratio"]*source["weight_per_calibrated_energy"]
    assert low<chosen**2/denom<high
    null_shear=math.sqrt(central)
    assert null_shear < factor*source["free_shear_bound"]
    return {"round":2462,"area_difference_from_separate_calibrations":round(central,15),
            "positive_weight_only_interval":[round(low,15),round(high,15)],
            "one_setting_extra_shear_amplitude_for_zero_difference":round(null_shear,12)}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    replay=cli.parse_args().check
    result=calculate()
    dest=HERE/"calibration_results.json"
    if dest.exists() or replay:
        assert result==json.loads(dest.read_bytes())
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2462 calibration",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
