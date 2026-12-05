"""Independent all-occupancy stress bound and a clock-scheduled strain-response witness."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def read(filename):
    return json.loads((HERE/filename).read_text(encoding="utf8"))


def momentum_slot_bound(radius,lengths):
    # Expand radius infinitesimally so a floating-point boundary cannot omit an integer.
    limits=[radius*l/(2*math.pi) for l in lengths]
    enlarged=radius+1e-10
    count=0
    for nx in range(-math.ceil(limits[0]),math.ceil(limits[0])+1):
        for nz in range(-math.ceil(limits[2]),math.ceil(limits[2])+1):
            rad=enlarged**2-(2*math.pi*nx/lengths[0])**2-(2*math.pi*nz/lengths[2])**2
            if rad>=0:
                count+=2*math.floor(math.sqrt(rad)*lengths[1]/(2*math.pi))+1
    return count


def sinc(x):
    return math.sin(x)/x if x else 1.


def pair_floor(t,row,tag):
    # One fixed pair at y=5 with all old spin/flavor channels. The mass-induced
    # detuning dispersion is below 1e-18 in these units. Use a uniform sinc bound.
    delta=abs(row["signed_mismatch_GeV"])/125+1e-12
    p8=row[tag]["conditional_first_order"]
    first_floor=p8*(t/8)**2*(1-(t*delta/2)**2/6)**2
    x=t*row[tag]["norm_over_mH_upper"]
    err=x**3*math.cosh(x)/6
    return row["one_higgs_all_start_weight_lower"]*max(0,(1-1e-9)*math.sqrt(first_floor)-err)**2


def compute():
    old=read("../2893/results.json")
    radar=read("../2883/results.json")
    row=next(r for r in read("../2892/results.json")["rows"] if r["n"]==5)
    radii=(30,60)
    lengths=(2,128,16)
    V=math.prod(lengths)
    slot=momentum_slot_bound(radii[1],lengths)
    mean=old["source_mean_number_upper"]
    m2=mean*(1+mean)
    T,h,l=7.5,3.5,.25
    time_radar=2*l*h*h*(7*h*h/6+2*l*h+4*l*l/3)
    # w convolution of two uniform [0,h] intervals and [0,2*l].
    def weight(t):
        pos=lambda z:max(z,0.)**2/2
        return sum(sign*(pos(t-z)-pos(t-z-2*l)) for z,sign in [(0,1),(h,-2),(2*h,1)])
    a,b0=1e-4,7.
    assert 0<weight(a)<weight(b0) and math.isclose(weight(a),a*a/2)
    rows={}
    for name in ("A","B"):
        ks=old["models"][name]["all_momentum_Ksup2_upper"]*(1+1e-12)
        coef=ks*m2*(180+120*math.sqrt(slot))/V
        H=coef*T**3/3
        R=coef*time_radar
        secs=R*radar["kappa"]*radar["proper_time_unit_s"]
        early_upper=ks*a*a*m2
        floor=pair_floor(b0,row,name)
        gap=floor-early_upper
        assert gap>0
        GR=weight(a)*gap/V
        shear_lower=pair_floor(T,row,name)/V
        rows[name]=dict(stress_bound_over_t_squared=coef,stress_error_at_7p5=coef*T*T,
                        H_response_error=H,radar_coefficient_error=R,
                        first_order_radar_error_seconds=secs,relative_radar_error=R/radar["radar_curvature_over_kappa"],
                        mean_pair_count_earlier_upper=early_upper,mean_pair_count_at_7_lower=floor,
                        mean_pair_count_difference_lower=gap,
                        strain_phase_to_IH_abs_slope_lower=shear_lower,
                        scheduled_strain_phase_to_IR_abs_slope_lower=GR,
                        gain_sufficing_to_exceed_free_radar=radar["radar_curvature_over_kappa"]/GR*(1+1e-10))
    return dict(active_parent_slots_upper=slot,Poisson_second_moment=m2,
                radar_error_weighted_T_squared=time_radar,chart_volume=V,
                schedule_a_b0=[a,b0],schedule_min_weight=weight(a),results=rows)


def check(fresh,saved):
    if isinstance(fresh,dict):
        return fresh.keys()==saved.keys() and all(check(fresh[k],saved[k]) for k in fresh)
    if isinstance(fresh,list):
        return all(check(x,y) for x,y in zip(fresh,saved))
    return math.isclose(fresh,saved,rel_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=compute()
    if args.check:
        assert check(out,read("independent_results.json"))
    else:
        (HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("2894 frozen stress, radar integration and strain-response gap PASS")
