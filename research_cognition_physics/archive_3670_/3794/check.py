"""Same Io, orbital loss and coverage-qualified surface heat."""
from pathlib import Path
import argparse
import json
import math
from itertools import product
HERE=Path(__file__).resolve().parent
def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))

def compute(cfg):
    r=cfg["radius_km"]*1e3
    area=4*math.pi*r*r
    n=2*math.pi/(86400*cfg["mean_sidereal_period_days"])
    e=cfg["forced_eccentricity"]
    unit=(21/2)*(n*r)**5/cfg["G_SI"]*e**2
    kr=(cfg["park_reference_radius_km"]/cfg["radius_km"])**5
    forecasts={}
    for name,scale,params in [("Lainey",1.,cfg["k_loss_2009"]),("Park",kr,cfg["k_loss_2024_online"])]:
        k,s=params
        forecasts[name]={"common_radius_loss":scale*k,"P_TW":unit*scale*k/1e12,
                         "width_TW":unit*scale*s/1e12,"surface_W_m2":unit*scale*k/area,
                         "width_W_m2":unit*scale*s/area}
    obs=cfg["PPR_emission_scenarios"]
    f0=forecasts["Lainey"]["surface_W_m2"]
    df=forecasts["Lainey"]["width_W_m2"]
    rows=[]
    for obs_i in obs:
        f=obs_i["fraction"]; x=obs_i["representative_W_m2"]; y=obs_i["one_Loki_W_m2"]
        tile=f*x
        unobserved=(f0-tile)/(1-f)
        dA=cfg["PPR_fraction_rounding_halfunit"]
        dx=cfg["PPR_global_rounding_halfunit_W_m2"]
        fvals=[f-dA,f+dA]
        interval=[(q-a*b)/(1-a) for q,a,b in product((f0-df,f0+df),fvals,(x-dx,x+dx))]
        rows.append({"name":obs_i["name"],"direct_tile_TW_at_reported_background":tile*area/1e12,
                     "global_TW_two_scenarios":[area*y/1e12,area*x/1e12],
                     "remaining_TW_central_tide":area*(f0-tile)/1e12,
                     "required_remaining_mean_W_m2":unobserved,
                     "remaining_mean_with_loss_and_print_rounding":[min(interval),max(interval)],
                     "apparent_single_Loki_TW_if_only_Loki_differs":(x-y)*f/(1-f)*area/1e12,
                     "implied_loss_with_steady_and_full_IR_scenarios":[y*area/unit,x*area/unit],
                     "extra_heat_or_negative_storage_residual_TW":[(y-f0)*area/1e12,(x-f0)*area/1e12]})
        assert math.isclose(f*x+(1-f)*unobserved,f0)
    excess=cfg["counterexample_power_TW"]
    duration=cfg["counterexample_years"]*cfg["seconds_per_year"]
    return {"angular_f_per_s":n,"forcing_cycles_per_day":86400*n/(2*math.pi),"area_m2":area,
            "power_per_loss_TW":unit/1e12,"natural_dimensionless_power":21/2*cfg["k_loss_2009"][0],
            "park_loss_radius_factor":kr,"orbital":forecasts,"heat_windows":rows,
            "ground_IR_floor_approx_TW":cfg["Veeder_1994_floor_W_m2"]*area/1e12,
            "catalog_to_central_lainey_ratio":cfg["volcanic_catalog_2024_TW"]/forecasts["Lainey"]["P_TW"],
            "counterexample_extra_unseen_flux_W_m2":excess*1e12/((1-obs[0]["fraction"])*area),
            "ten_year_buffer_J":excess*1e12*duration,
            "power_step_needed_to_separate_2009_halfwidths_TW":2*forecasts["Lainey"]["width_TW"]}


def similar(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(similar(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(similar(x,y) for x,y in zip(a,b))
    if isinstance(a,str):return a==b
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-11)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    o=ap.parse_args()
    result=compute(read("inputs.json"))
    if o.check:
        assert similar(result,read("results.json"))
        print("3794 tidal power, Love reference radius, missing heat and storage checked")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
