"""Timed NS-WD systems: dipole threshold and inclination-independent damping."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def factor(length, lambda_au):
    if lambda_au == "infinite":
        return 1.
    return max(0.,1-(length/lambda_au)**2)**1.5


def binary(data, const, model):
    P=data["period_d"]*const["day_s"]
    tsun=const["GM_sun_m3_s2"]/const["c_m_s"]**3
    mass_function=(2*math.pi/P)**2*data["x_light_s"]**3/tsun
    assert abs(mass_function-data["f_printed_solar"])<data["f_width_solar"]
    Q=data["ratio"]
    n=model["width_multiplier_for_stress_test"]
    charge=model["charge_contrast"]
    mu=mass_function*Q*(1+Q)
    coefficient=4*math.pi**2*tsun*mu/P
    direct=(2*math.pi)**4*(data["x_light_s"]/P)**3*Q*(1+Q)
    assert math.isclose(coefficient,direct,rel_tol=3e-15)
    robust_Q=Q-n*data["ratio_width"]
    mu_min=(data["f_printed_solar"]-n*data["f_width_solar"])*robust_Q*(1+robust_Q)
    conservative=4*math.pi**2*tsun*mu_min/P
    max_loss=-data["Pdot_fs_s"]+n*data["Pdot_width_fs_s"]+data["additional_positive_budget_fs_s"]
    length=const["c_m_s"]*P/(2*math.pi*const["AU_m"])
    results=[]
    for lam in model["ranges_AU"]:
        s=factor(length,lam)
        least=conservative*charge**2*s*1e15
        results.append(dict(range_AU=lam,fundamental_flux_factor=s,
                            central_min_loss_fs_s=coefficient*charge**2*s*1e15,
                            conservative_min_loss_fs_s=least,
                            conservative_min_positive_offset_beyond_budget_fs_s=max(0.,least-max_loss),
                            charge_bound_from_full_budget=math.sqrt(max_loss*1e-15/(conservative*s)) if s else None,
                            second_harmonic_relative_to_massless_circular_to_order_e2=
                                4*(data["ecc"]+n*data["ecc_width"])**2*factor(length/2,lam)))
    ratio=max_loss*1e-15/(conservative*charge**2)
    crossover=length/math.sqrt(1-ratio**(2/3)) if ratio<1 else None
    return dict(period_s=P,threshold_range_AU=length,mass_function_solar=mass_function,
                central_min_reduced_mass_solar=mu,stress_min_reduced_mass_solar=mu_min,
                total_loss_budget_fs_s=max_loss,range_crossing_budget_AU=crossover,
                reported_kinematic_terms_fs_s=[P*h*1e15 for h in data.get("kinematic_rates_per_second",[])],
                rows=results)


def compute(inp):
    c,m=inp["constants"],inp["registered_model"]
    triple=inp["J0337"]
    P=triple["outer_period_d"]*c["day_s"]
    R=(c["GM_sun_m3_s2"]*sum(triple["masses_solar"])*(P/(2*math.pi))**2)**(1/3)/c["AU_m"]
    e=triple["outer_eccentricity"]
    triples=[]
    for lam in m["ranges_AU"]:
        def y(r):
            x=0 if lam=="infinite" else r/lam
            return (1+x)*math.exp(-x)
        a=m["weak_charge_nearby_witness"]
        def delta(r):
            return y(r)*a*m["charge_contrast"]/(1+y(r)*a*a)
        triples.append(dict(range_AU=lam,static_force_factor=y(R),
                exact_neutral_model_delta=0.,near_neutral_delta_ppm=1e6*delta(R),
                near_neutral_delta_apsides_ppm=[1e6*delta(R*(1+e)),1e6*delta(R*(1-e))]))
    return dict(triple_outer_nominal_AU=R,triple=triples,
                binaries={name:binary(inp[name],c,m) for name in ("J1738","J0348")})


def check(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(check(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(check(v,w) for v,w in zip(a,b))
    if a is None or isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=5e-10,abs_tol=1e-19)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    res=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if args.check:
        assert check(res,json.loads(path.read_text(encoding="utf-8")))
        print("3663 OK")
    else:
        path.write_text(json.dumps(res,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
