"""Finite-temperature error from transverse bands for the three calibrated ideal Weyl scans."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cartan_response as source

HERE=Path(__file__).resolve().parent


def tail_heat(x):
    return (6/math.pi**2)*(x*x+2*x+2)*math.exp(-x)


def thermal_and_electric_leaks(flux, alpha):
    nu=abs(flux)
    if nu:
        a=math.sqrt(4*math.pi*nu)*alpha
        q=math.exp(-a)
        # n=1 plus a monotone integral over real n>=1.
        thermal=tail_heat(a)+(6/math.pi**2)*(2/a**2)*(a**3+5*a*a+12*a+12)*q
        electric=2*q*(1+2*(a+1)/a**2)
        return nu*thermal,nu*electric
    a=2*math.pi*alpha
    q=math.exp(-a)
    # Two transverse states in the first shell; for shell j>=1 use (2j+3)^2<=25j^2.
    sum_j2=q*(1+q)/(1-q)**3
    sum_j4=q*(1+11*q+11*q*q+q**3)/(1-q)**5
    return (2*tail_heat(a/2)+25*(6/math.pi**2)*(a*a+2*a+2)*sum_j4,
            4*math.exp(-a/2)+50*sum_j2)


def run():
    alpha=8
    variants={}
    for charges in source.partitions(18,648):
        rows=3*source.family(False)+[(n,0,0,0) for n in charges]
        settings=[]
        for k in (-1,0,1):
            B=(k,5,8,17)
            hk=gk=0.
            for row in rows:
                th,el=thermal_and_electric_leaks(source.dot(row,B),alpha)
                hk+=2*th
                gk+=2*row[0]**2*el
            settings.append((hk,gk))
        diff=[(settings[0][i]+2*settings[1][i]+settings[2][i])/2 for i in (0,1)]
        assert max(diff)<1e-5
        variants[",".join(map(str,charges))]={"per_setting_heat_Yconductance_bounds":
                  [[float(format(t,".8g")) for t in pair] for pair in settings],
                  "half_second_difference_error_bounds":[float(format(t,".8g")) for t in diff]}
    # Guard the inverse problem before selecting an integer partition. At a nonzero
    # side setting the two-sided LLL counts are lower bounds on each positive total.
    # Independent raw residual upper bounds <19 and <649 imply these integer caps.
    nonsinglets=3*source.family(False)
    sum_n, sum_n3, max_n = 18,648,8
    settings=[]
    for k in (-1,0,1):
        B=(k,5,8,17)
        known_h=known_g=0.
        for row in nonsinglets:
            th,el=thermal_and_electric_leaks(source.dot(row,B),alpha)
            known_h+=2*th
            known_g+=2*row[0]**2*el
        if k==0:
            th,el=thermal_and_electric_leaks(0,alpha)
            # At most 18 species, and sum of squared charges is <=8*18.
            allowance=(2*sum_n*th,2*max_n*sum_n*el)
        else:
            th,el=thermal_and_electric_leaks(1,alpha)
            # The tail per unit of degeneracy decreases with the first gap.
            allowance=(2*sum_n*th,2*sum_n3*el)
        settings.append((known_h+allowance[0],known_g+allowance[1]))
    universal=[(settings[0][i]+2*settings[1][i]+settings[2][i])/2 for i in (0,1)]
    # Derive the same caps using only the already retained three-scan differences.
    # For the lower bound on each difference the side excited-state terms may be set to zero.
    center=(0,5,8,17)
    center_known_h=sum(2*thermal_and_electric_leaks(source.dot(w,center),alpha)[0] for w in nonsinglets)
    center_known_g=sum(2*w[0]**2*thermal_and_electric_leaks(source.dot(w,center),alpha)[1] for w in nonsinglets)
    h0,g0=thermal_and_electric_leaks(0,alpha)
    heat_cap=math.floor((18+0.1+center_known_h)/(1-2*h0))
    charge_cube_cap=math.floor(648+0.1+center_known_g+2*g0*heat_cap**2)
    assert (heat_cap,charge_cube_cap)==(18,648)
    assert max(universal)<1e-5
    assert all(record["half_second_difference_error_bounds"][i]<=universal[i]*(1+1e-6)
               for record in variants.values() for i in (0,1))
    return {"hbar_v_over_LkT":alpha,
            "caps_from_only_half_differences_at_upper_18p1_648p1":[heat_cap,charge_cube_cap],
            "raw_side_residual_upper_guards_strict":[19,649],
            "integer_cap_before_classification":{"sum_n":sum_n,"sum_n3":sum_n3,"max_n":max_n},
            "uniform_half_difference_error_before_selecting_any_partition":
                        [float(format(t,".9g")) for t in universal],"spin_boundary":"antiperiodic across first transverse cycle, periodic across second",
            "window":"linear response, exact ideal Weyl bands with registered velocity and area throughout populated energy range",
            "variants":variants}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    value=run()
    body=json.dumps(value,sort_keys=True,indent=2)+"\n"
    path=HERE/"finite_band_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=value:
            raise SystemExit("2605 finite-window bounds changed")
    else:
        path.write_text(body,encoding="utf-8")
    print("2605 finite window",hashlib.sha256(body.encode()).hexdigest()[:12])
