"""Bellec et al., PRB 88 115437, Table I, Eqs 14/17 and the separately reported square doublet."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent
PLANCK=6.62607015e-34
# GHz and dimensionless ratios, all t's negative in the authors' convention.
TABLE={
    "square":[(13,6.6603,-.0298,-.2816),(15,6.6549,-.0169,-.2879)],
    "honeycomb":[(13,6.6535,-.0292,-.1252,-.0324),(15,6.6563,-.0159,-.0910,-.0709)],
}


def read(geometry,row):
    d,nu,t1,*ratios=row
    abs_t=[abs(t1)*1000]+[-r*abs(t1)*1000 for r in ratios]
    nu*=1000
    distances=[d,d*(math.sqrt(2) if geometry=="square" else math.sqrt(3))]
    if geometry=="square":
        t,s=abs_t
        center=nu+4*s
        half=4*t
    else:
        t,s,r=abs_t
        distances.append(2*d)
        center=nu+6*s
        half=3*(t+r)
    result=dict(d_mm=d,abs_hoppings_mhz=abs_t, actual_distances_mm=distances, onsite_mhz=nu,
                edges_mhz=[center-half,center+half], bin_mhz=2*half/24, model_dos_fwhm_mhz=.005*2*half)
    if geometry=="honeycomb":
        result["saddle_split_mhz"]=2*(t-3*r)
        assert abs((2*half-3*result["saddle_split_mhz"])/24-r)<1e-12
    return result


def solve():
    out={}
    for geo,table in TABLE.items():
        rows=[read(geo,entry) for entry in table]
        lo,hi=rows
        derivative=[(j-i)/(b-a) for a,b,i,j in zip(lo["actual_distances_mm"],
            hi["actual_distances_mm"],lo["abs_hoppings_mhz"],hi["abs_hoppings_mhz"])]
        shifts=[j-i for i,j in zip(lo["edges_mhz"],hi["edges_mhz"])]
        forces=[-PLANCK*x*1e9/(hi["d_mm"]-lo["d_mm"]) for x in shifts]
        out[geo]=dict(rows=rows,actual_bond_secants_mhz_per_mm=derivative,edge_shifts_mhz=shifts,
                      interval_force_n_per_photon=forces, two_modes_force_sum=sum(forces))
    h=out["honeycomb"]
    low,high=h["rows"]
    inversion=high["abs_hoppings_mhz"][2]-low["abs_hoppings_mhz"][2]
    # If printed baseline |t1| and ratio are rounded to the displayed decimal places.
    def mag_bounds(t,ratio):
        return [(t-.05)*(ratio-.00005),(t+.05)*(ratio+.00005)]
    c1=mag_bounds(29.2,.0324)
    c2=mag_bounds(15.9,.0709)
    shifts=h["edge_shifts_mhz"]
    halfwidth_low=low["bin_mhz"]/2
    halfwidth_high=high["bin_mhz"]/2
    near_order=(low["abs_hoppings_mhz"][2]-high["abs_hoppings_mhz"][1])/(
        low["actual_distances_mm"][2]-high["actual_distances_mm"][1])
    out["identification"]=dict(
        third_inversion_mhz=inversion, decimal_rounding_inversion_range=[c2[0]-c1[1],c2[1]-c1[0]],
        common_feature_error_for_inversion_mhz=1.5*inversion,
        example_halfbin_error_for_inversion_mhz=(halfwidth_low+halfwidth_high)/3,
        max_common_edge_error_for_sign_mhz=[abs(x)/2 for x in shifts],
        max_common_edge_error_for_sum_sign_mhz=abs(sum(shifts))/4,
        near_equal_distances_slope_mhz_per_mm=near_order)
    # The protected doublet of a 15 by 15 open array with four and four diagonal links.
    t,s=out["square"]["rows"][0]["abs_hoppings_mhz"]
    center=out["square"]["rows"][0]["onsite_mhz"]
    def standing(m,n):
        x,y=[math.cos(i*math.pi/16) for i in (m,n)]
        return center+2*t*(x+y)+4*s*x*y
    modes=[standing(*pair) for pair in [(1,1),(1,2),(2,1)]]
    assert modes[1]==modes[2] and inversion>0
    out["square_independent_doublet"]=dict(ideal_open_modes_mhz=modes, observed_split_mhz=1.1,
                observed_local_resonance_width_mhz_about=10, minimum_signed_breaking_norm_mhz=.55)
    reported=(6.8037,6.8024)
    out["other_honeycomb_doublet"]=dict(d_mm=12, measured_ghz=reported,
                                         splitting_mhz=round(1000*(reported[0]-reported[1]),8))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=solve()
    path=HERE/"independent_results.json"
    if args.check:
        # Only standard IEEE arithmetic and elementary functions are needed.
        def close(x,y):
            if isinstance(x,dict):
                return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
            if isinstance(x,(list,tuple)):
                return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
            return math.isclose(x,y,rel_tol=2e-10,abs_tol=1e-35)
        assert close(result,json.loads(path.read_bytes()))
        print("3490 independent OK: fitted long bonds, resolution, square doublet and conditional photon work")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
