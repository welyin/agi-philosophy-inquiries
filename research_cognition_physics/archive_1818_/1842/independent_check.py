"""Finite interior pencils on the archived periodic box with positive support."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent
RESULTS=json.loads((HERE.parent/"1838"/"results.json").read_bytes())["rows"]


def close(x,y,tol=2e-9):
    assert abs(x-y)<tol,(x,y)


def sharp_band_limit(mean,ceiling,fraction):
    """Achievable by nonnegative constant densities on two strips and the rest."""
    if mean<fraction*ceiling:
        a,b,r=mean/fraction,0.,0.
    elif mean>(1-fraction)*ceiling:
        a,b,r=ceiling,ceiling-(ceiling-mean)/fraction,ceiling
    else:
        a,b,r=ceiling,0.,(mean-fraction*ceiling)/(1-2*fraction)
    for s in (a,b,r):
        assert -1e-12<=s<=ceiling+1e-12
    close(fraction*(a+b)+(1-2*fraction)*r,mean)
    bound=min(ceiling,mean/fraction,(ceiling-mean)/fraction)
    close(a-b,bound)
    return bound


def screen_trace(x, y, px, py, amplitude):
    """Linear metric of the periodic, zero-mean change from uniform support."""
    def metric(xcoord, ycoord):
        xx=-2*amplitude*px*math.cos(ycoord)
        yy=-2*amplitude*py*math.cos(xcoord)
        half=(xx+yy)/2
        return (half,xx-half,yy-half,-half)

    step=.17
    # This stencil is exact on the constant and first periodic harmonics.
    denominator=4*math.sin(step/2)**2
    def transverse(xcoord):
        _,_,yy,zz=metric(xcoord,y)
        return yy+zz
    def null(ycoord):
        tt,xx,_,_=metric(x,ycoord)
        return tt+xx
    derivative_x=(transverse(x-step)-2*transverse(x)+transverse(x+step))/denominator
    derivative_y=(null(y-step)-2*null(y)+null(y+step))/denominator
    return -(derivative_x+derivative_y)/2


def run():
    amplitude=.5
    width=math.pi/6
    aperture=width/math.pi
    sinc=math.sin(width)/width
    mesh=[2*math.pi*j/36 for j in range(36)]
    rows={}
    for lam in (-1,0,1):
        old=RESULTS[f"t2_lambda{lam}"]
        p0=old["residual_KG_energy_over_gap"]
        px,py=(v-p0 for v in old["null_contractions_times_volume_over_gap"][:2])
        close(p0,4/9)
        close(px+py,2/9)
        support_energy=(1+amplitude)*(px+py)
        total_energy=p0+support_energy
        sxx=[];syy=[]
        for x,y in itertools.product(mesh,repeat=2):
            sx=px*(1+amplitude*math.cos(y))
            sy=py*(1+amplitude*math.cos(x))
            dust=support_energy-sx-sy
            assert dust>=-1e-14
            close(sx+sy+dust,support_energy)
            assert 0<=max(sx,sy)<=support_energy+1e-14
            sxx.append(px-sx)
            syy.append(py-sy)
        close(sum(sxx)/len(sxx),0)
        close(sum(syy)/len(syy),0)
        plus=total_energy-amplitude*px*sinc
        minus=total_energy+amplitude*px*sinc
        direct=sum(math.cos(width*(2*(j+.5)/4096-1)) for j in range(4096))/4096
        close(direct,sinc,5e-9)
        for x,y in itertools.product((0.,.71,2.),(.22,1.94,math.pi)):
            close(screen_trace(x,y,px,py,amplitude),-amplitude*px*math.cos(y))
        rows[str(lam)]={"x_pressure":round(px,10),"y_pressure":round(py,10),
            "common_total_density":round(total_energy,10),
            "null_two_strip_means":[round(plus,10),round(minus,10)],
            "window_difference":round(plus-minus,10),
            "normalized_linear_optical_trace_at_y0_relative_to_uniform":
                round(screen_trace(.71,0.,px,py,amplitude),10),
            "sharp_abs_window_difference_for_free_profile":
              round(sharp_band_limit(px,(1+amplitude)*px,aperture),10)}
    for mean in [0.,.03,.5,.96,1.]:
        sharp_band_limit(mean,1.,aperture)
    diff=rows["1"]["window_difference"]-rows["-1"]["window_difference"]
    return {"pressure_units":"source energy gap / periodic box volume",
        "incoming_field_1838_time":"twice its registered contact",
        "x_and_y_string_mean_energy":"2/9",
        "same_support_energy_including_dust":"1/3",
        "single_strip_fraction":"1/6","profiles":rows,
        "differenced_two_sources_two_strips":round(diff,10),
        "uniform_support_competitor_same_differenced_readout":0.,
        "per_probe_error_budget_for_example":.005}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=HERE/"independent_results.json"
    data=run()
    if args.check:
        if data!=json.loads(out.read_bytes()):
            raise SystemExit("Finite-beam support receipt differs.")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("1842 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
