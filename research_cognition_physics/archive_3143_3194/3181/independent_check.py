"""Discriminate Dirac / complex-scalar matter from uncurved two-point spectra."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def run():
    # In units of the common mass and alpha Q^2/pi; y is threshold velocity.
    nodes,weights=np.polynomial.legendre.leggauss(96)
    y,w=(1+nodes)/2,weights/2
    kernels=[y*y*(3-y*y)/12,y**4/24]
    b=[F(1,15),F(1,120)]
    m2=[F(1,140),F(1,1680)]
    c=[-F(1,360),F(1,720)]
    for kernel,first,second in zip(kernels,b,m2):
        assert np.isclose(w@kernel,float(first),rtol=1e-12)
        assert np.isclose(w@(kernel*(1-y*y)/4),float(second),rtol=1e-12)

    def ratio(z):
        return np.array([w@(kernel/(1+z*(1-y*y)))/float(first) for kernel,first in zip(kernels,b)])
    first_point=ratio(1.0)
    second_point=ratio(0.25)
    output={}
    for name,(nd,ns) in {"one_dirac":(1,0),"one_complex_scalar":(0,1),
                          "one_dirac_two_scalars":(1,2),"one_dirac_one_scalar":(1,1)}.items():
        slope=nd*b[0]+ns*b[1]
        h=(nd*m2[0]+ns*m2[1])/slope
        relative=(nd*c[0]+ns*c[1])/slope
        fraction=nd*b[0]/slope
        assert fraction==28*h-2
        assert relative==(4-5*fraction)/24
        f=float(fraction)
        observed=first_point[1]+f*(first_point[0]-first_point[1])
        reconstructed=(observed-first_point[1])/(first_point[0]-first_point[1])
        holdout=second_point[1]+reconstructed*(second_point[0]-second_point[1])
        assert np.isclose(f,reconstructed)
        output[name]={"m2_slope_in_alpha_over_pi":str(slope),"dirac_slope_fraction":str(fraction),
                      "m2_times_M2_over_B":str(h),"cW_over_B":str(relative),
                      "flat_slope_ratio_at_Q2_equal_4m2":round(observed,10),
                      "heldout_ratio_at_Q2_equal_m2":round(holdout,10)}
    assert c[0]+2*c[1]==0
    return {"species_tests":output,"finite_readout_error_multiplier_for_dirac_fraction":
            round(1/abs(first_point[0]-first_point[1]),8),
            "absolute_error_multiplier_for_cW_over_B":round(5/(24*abs(first_point[0]-first_point[1])),8)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        assert result==json.loads((HERE/"independent_results.json").read_text(encoding="utf-8"))
        print("3181 independent OK")
    else:
        print(json.dumps(result,indent=2))
