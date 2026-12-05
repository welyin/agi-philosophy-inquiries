"""Bound the charge inversion at finite precision without assuming independent Gaussian errors."""
from pathlib import Path
import argparse
import hashlib
from itertools import product
import json
import math
from check import response


def ranges(params):
    m=params["masses"]
    qs=[*params["calibration_momenta"],params["holdout_momentum"]]
    truth=[response(q,m,params["charges_for_forward_generation"],params["spacing"],params["omega"],64) for q in qs]
    energy_fraction=.01
    distance_width=.01
    def corners(j):
        observed=truth[j]
        return [(observed["geometry"]+k*distance_width,
                 qs[j]**2/(2*observed["mean"]*(1+t*energy_fraction)))
                for k,t in product((-1,1),repeat=2)]
    slopes=[]; ratios=[]; held=[]
    for (g0,z0),(g1,z1) in product(corners(0),corners(1)):
        slope=(z1-z0)/(g1-g0); intercept=z0-slope*g0
        x=(1-intercept/m[1])/(1/m[0]-1/m[1])
        y=intercept-x
        assert x>0 and y>0 and slope>0
        slopes.append(slope); ratios.append(math.sqrt(y/x))
        for gh in (-distance_width,distance_width):
            expected=intercept+slope*(truth[-1]["geometry"]+gh)
            held.append(qs[-1]**2/(2*expected))
    def endpoints(xs):
        return [round(min(xs),8),round(max(xs),8)]
    assert min(held)<truth[-1]["mean"]<max(held)
    mass_eV=20*931.49410242e6
    energy_eV=.001
    pc=math.sqrt(mass_eV*energy_eV)
    return {"assumed_absolute_geometry_error":distance_width,
            "assumed_mean_transfer_relative_error":energy_fraction,
            "relative_charge_conservative_interval":endpoints(ratios),
            "cross_term_slope_interval":endpoints(slopes),"third_mean_energy_interval":endpoints(held),
            "illustrative_mass_unit_u":20,"illustrative_energy_unit_meV":1,
            "mean_spacing_angstrom":round(params["spacing"]*1973.269804/pc,5),
            "sample_momenta_keV_over_c":[round(q*pc/1000,5) for q in qs]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    folder=Path(__file__).resolve().parent
    result=ranges(json.loads((folder/"inputs.json").read_text(encoding="utf-8")))
    out=folder/"window_results.json"
    if checking:
        assert json.loads(out.read_text(encoding="utf-8"))==result
    else:
        out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
