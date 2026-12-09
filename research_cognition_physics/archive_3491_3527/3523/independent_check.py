"""Kepler-orbit energy and angular-momentum bookkeeping for a directed relativistic wind."""
import argparse
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def calculate():
    c=299792458.
    solar_time=4.92549095e-6
    ma,mb=1.338,1.249
    pb=.1022515592973*86400
    e=.08778
    signal=2.9e-17
    n=2*math.pi/pb
    mu=(ma+mb)*solar_time*c**3
    a=(mu/n**2)**(1/3)
    v0=n*a
    count=8192
    root=math.sqrt(1-e*e)
    vbar=invbar=fixed=central=ex_per_acc=ey_per_acc=0.
    for j in range(count):
        E=2*math.pi*(j+.5)/count
        t_factor=1-e*math.cos(E)
        x,y=a*(math.cos(E)-e),a*root*math.sin(E)
        vx,vy=-v0*math.sin(E)/t_factor,v0*root*math.cos(E)/t_factor
        v=math.hypot(vx,vy)
        vbar+=t_factor*v/count
        invbar+=t_factor/v/count
        fixed+=t_factor*(vx+vy)/math.sqrt(2)/count
        central+=t_factor*(vx*x+vy*y)/(a*t_factor**3)/count
        ax,ay=vx/v,vy/v
        h=x*vy-y*vx
        dh=x*ay-y*ax
        ex_per_acc+=t_factor*(ay*h+vy*dh)/(count*mu)
        ey_per_acc-=t_factor*(ax*h+vx*dh)/(count*mu)
    assert abs(fixed/v0)<1e-13 and abs(central/v0)<1e-13
    ratio=1.5*(ma+mb)/ma*(c/v0)*(vbar/v0)
    per_signal=1/ratio
    # Use actual isotope mass-loss scale to estimate physical acceleration and eccentricity signature.
    lum_per_ma=signal*((ma+mb)/ma)*c*c/(2*pb)
    rocket_acc=per_signal*lum_per_ma/c
    de_dt=a*(1-e*e)/(e*mu)*rocket_acc*(vbar-v0**2*invbar)
    assert math.isclose(de_dt,rocket_acc*ex_per_acc,rel_tol=2e-10)
    assert abs(ey_per_acc)*v0<2e-14
    e_rate=de_dt*86400*365.25
    work_fraction=per_signal*mb/(ma+mb)*vbar/c
    direct=3*pb*a/mu*rocket_acc*vbar
    assert math.isclose(direct,signal,rel_tol=1e-13)
    return {"inputs":{"mass_A_solar_rounded":ma,"mass_B_solar_rounded":mb,"orbital_period_s":pb,
                      "eccentricity_rounded":e,"isotropic_Pbdot_scale":signal},
            "semimajor_axis_m":a,"mean_relative_speed_m_s":vbar,
            "directed_to_mass_loss_ratio_for_unit_momentum_fraction":ratio,
            "momentum_fraction_for_equal_signal":per_signal,"fraction_for_ten_percent_bias":.1*per_signal,
            "absolute_LOS_acceleration_for_ten_percent_m_s2":c*.1*signal/pb,
            "published_acceleration_error_over_ten_percent_target":[1e-17/(.1*signal),1.1e-17/(.1*signal)],
            "phase_locked_acceleration_of_A_m_s2":rocket_acc,
            "directed_orbital_work_over_luminosity_at_equal_signal":work_fraction,
            "conditional_eccentricity_drift_per_Julian_year":e_rate,
            "eclipse_frequency_averaged_orbital_fraction_from_duration":26.6/pb,
            "eclipse_fraction_uncertainty_from_0p6s":.6/pb}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            same(a[key],b[key])
    elif isinstance(a,list):
        for u,v in zip(a,b):
            same(u,v)
    else:
        assert math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-30)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        same(out,json.loads(path.read_text(encoding="utf-8")))
        print("3523 independent relativistic wind and orbital energy-budget check passed")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
