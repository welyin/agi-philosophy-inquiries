"""Serial optical transfer of two COMPLETE payout stations. All ray traces use Decimal."""
import argparse
from decimal import Decimal as D, getcontext
from pathlib import Path
import json
import hashlib
import itertools


getcontext().prec = 70
HERE=Path(__file__).resolve().parent
PI=D("3.14159265358979323846264338327950288419716939937510582097494459")


def read(rel):
    return json.loads((HERE/rel).read_bytes(),parse_float=D,parse_int=D)


def layer_list(emit, te, shift, rest, gap, x, d, mass):
    e=gap/2
    if not emit:
        return [(x-d+shift,mass),(x+shift,rest),(x+d+shift,mass)]
    left=(mass*(x-d)+e*(x+te))/(mass+2*e)
    right=x+d+e*(x-te)/mass
    return [(left+shift,mass+2*e),(x+shift,rest-2*e),(right+shift,mass)]


def moments(released, held):
    return [sum(q*s**k for s,q in released)-sum(q*s**k for s,q in held)
            for k in (0,1,2)]


def jacobi(slabs, slope, coupling, end):
    width,speed,previous = D(1),slope,D(0)
    for location,weight in slabs:
        width+=speed*(location-previous)
        assert 0<width<2
        speed-=coupling*weight*width
        previous=location
    return width+(end-previous)*speed


def solve(times, slope, aperture, coupling, end, shifts, rest, material):
    stations=[[layer_list(k,t,offset,rest,*material) for k in (0,1)]
              for t,offset in zip(times,shifts)]
    mom=[moments(emit,hold) for hold,emit in stations]
    for mm in mom:
        assert abs(mm[0])+abs(mm[1])<D("1e-60")
    arr={}
    for p,q in itertools.product((0,1),repeat=2):
        slabs=stations[0][p]+stations[1][q]
        assert all(x[0]<y[0] for x,y in zip(slabs,slabs[1:]))
        x,y=[jacobi(slabs,k,coupling,end) for k in slope]
        arr[p,q]=(x,y,aperture*x*y)
    mixed=[arr[1,1][k]-arr[0,1][k]-arr[1,0][k]+arr[0,0][k] for k in range(3)]
    contrast=D(45)/1736
    pred=2*aperture*coupling**2*mom[0][2]*mom[1][2]*slope[0]*slope[1]
    return {"I2_by_station":[m[2] for m in mom],"rho_mixed_length_x":mixed[0],
            "mixed_area_leading":pred,"mixed_area_exact_slabs":mixed[2],
            "class_difference_leading":contrast*pred,"class_difference_exact_slabs":contrast*mixed[2],
            "class_abs_higher_order":contrast*abs(pred-mixed[2])}


def run():
    old=read("../../archive_1855_1892/1870/inputs.json")
    pay=read("../../archive_1930_1965/1964/inputs.json")
    m=read("../../archive_1818_1854/1845/inputs.json")["receiver_rest_mass"]
    gap=read("../1981/results.json")["retuned_local_gap"]
    x,d=old["emitter_position"],old["receiver_separation_from_emitter"]
    cap=old["aperture_area"]
    grav=read("../../archive_1855_1892/1870/results.json")["optics"]["G_per_KG"]
    alpha=4*PI*grav/cap
    sub=cap/4
    rest=pay["central_mass_at_both_low"]+gap
    setup=(sub,alpha,D(26),[D(0),D(10)],rest,(gap,x,d,m))
    slopes={"parallel":[D(0)]*2,"expanding":[D(".02")]*2,
            "shear":[D(".02"),D("-.02")],"rank_one":[D(".02"),D(0)]}
    full={k:solve([D(1),D(1)],v,*setup) for k,v in slopes.items()}
    extra=solve([D(1),D(0)],slopes["expanding"],*setup)
    # Check perturbative scaling from an independent (unexpanded) positive-lens program.
    for k,v in slopes.items():
        reduced=(sub,alpha/D(1000000),*setup[2:])
        tiny=solve([D(1),D(1)],v,*reduced)
        assert abs(tiny["mixed_area_exact_slabs"]-tiny["mixed_area_leading"])<D("1e-29")
        assert abs(tiny["rho_mixed_length_x"])<D("1e-32")
    assert full["expanding"]["class_difference_leading"]==-full["shear"]["class_difference_leading"]
    errs0=[abs(full[k]["class_difference_exact_slabs"])/16 for k in ("expanding","shear")]
    return {"G_KG":grav,"gap":gap,"aperture":cap,"probe_initial_area":sub,
            "end_affine":26,"station_translations_t_x":[0,10],
            "occupation_covariance_contrast":D(45)/1736,"tau_1_1":full,
            "tau_1_0_expanding":extra,"sufficient_max_error_each_of_eight_means_vs_zero":
                min(errs0),"initial_affine_second_differences_h_point5":
                {k:2*D(".5")**2*sub*v[0]*v[1] for k,v in slopes.items()}}


def clean(v):
    if isinstance(v,D):
        return float(format(v,".11g"))
    if isinstance(v,dict):
        return {k:clean(w) for k,w in v.items()}
    if isinstance(v,list):
        return list(map(clean,v))
    return v


if __name__=="__main__":
    opts=argparse.ArgumentParser()
    opts.add_argument("--check",action="store_true")
    data=(json.dumps(clean(run()),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if opts.parse_args().check:
        assert path.read_bytes().replace(b"\r\n",b"\n")==data
    else:
        path.write_bytes(data)
    print("1983 independent",hashlib.sha256(data).hexdigest()[:12])
