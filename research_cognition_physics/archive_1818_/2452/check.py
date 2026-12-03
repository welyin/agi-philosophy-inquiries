"""Finite thermoelastic mirror, independent area estimator and certified signed windows."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def digits(x):
    return float(format(float(x), ".11g"))


def rhs(y, mass, cfg):
    t, bath, x, v, memory = y
    lam, drag = cfg["entropy_per_area_coordinate"], cfg["internal_friction"]
    g, cap = cfg["thermal_conductance"], cfg["heat_capacity_bath"]
    return np.array([-g*(t-bath) - lam*(1+t)*v + drag*v*v,
                     g*(t-bath)/cap, v, (lam*t-x-drag*v)/mass,
                     x-g*memory/cap])


def integrate(energy, mass, cfg, rate=1024):
    g, cap = cfg["thermal_conductance"], cfg["heat_capacity_bath"]
    lam, drag = cfg["entropy_per_area_coordinate"], cfg["internal_friction"]
    beta = g/cap
    y = np.array([energy, 0., 0., 0., 0.])
    ends = {int(u*rate) for pair in cfg["windows"] for u in pair}
    samples = {}
    h = 1/rate
    for step in range(max(ends)+1):
        t,b,x,v,memory = y
        total = t+lam*x+x*x/2+mass*v*v/2+cap*b
        assert abs(total-energy) < 1e-12
        area_heat = (g/lam)*(mass*v+(drag-beta*mass)*x+(1-beta*drag+beta**2*mass)*memory)
        assert abs(area_heat-cap*b) < 2e-13
        if step in ends:
            samples[step/rate] = (cap*b,area_heat,x,v,t,b)
        k1=rhs(y,mass,cfg)
        k2=rhs(y+h*k1/2,mass,cfg)
        k3=rhs(y+h*k2/2,mass,cfg)
        k4=rhs(y+h*k3,mass,cfg)
        y += h*(k1+2*k2+2*k3+k4)/6
    return samples


def nearest_int(num, den):
    return (2*num+den)//(2*den)


def certified_windows(cfg):
    # Exact rounded Euler polygon for the center case. All primary coefficients
    # below are locked to the rational certificate derived in proof.md.
    assert [cfg[k] for k in ("heat_capacity_bath","entropy_per_area_coordinate",
             "internal_friction","thermal_conductance","central_absorbed_energy")] == [10,2,.1,.1,.05]
    assert cfg["energy_band"]==[.048,.052] and cfg["maximum_deposition_duration"]==.01
    grid, rate = cfg["integer_grid"], cfg["integer_euler_steps_per_time"]
    times = {round(t*rate) for pair in cfg["windows"] for t in pair}
    t,b,x,v = grid//20,0,0,0
    integral, acc = 0, {}
    for step in range(max(times)+1):
        assert (t*t+10*b*b+x*x+v*v)*10**6 <= 61**2*grid**2
        if step in times:
            acc[step/rate] = integral
        nt = t+nearest_int(-(t-b)*grid-20*v*grid-20*t*v+v*v, 10*grid*rate)
        nb = b+nearest_int(t-b,100*rate)
        nx = x+nearest_int(v,rate)
        nv = v+nearest_int(20*t-10*x-v,10*rate)
        integral += t-b+nt-nb   # trapezoid for G*(t-b), denominator 20*rate*grid
        t,b,x,v = nt,nb,nx,nv
    round_drift = math.sqrt(13)*rate/(2*grid)
    residual = round_drift + 3.4/rate*(3.2*.061+1.1*.061**2+round_drift)
    extra_deposition_state = .01*(3.2*.055+1.1*.055**2)
    certificate = []
    for a,b in cfg["windows"]:
        center = (acc[b]-acc[a])/(20*rate*grid)
        conditioning = .1*math.sqrt(1.1)*(b-a)*math.exp(.2*b)
        err_center = conditioning*b*residual
        err_inputs = conditioning*(.002+extra_deposition_state)
        lo=math.floor((center-err_center-err_inputs)*1e7)/1e7
        hi=math.ceil((center+err_center+err_inputs)*1e7)/1e7
        certificate.append({"polygon_center":digits(center),"integration_error_ceiling":digits(err_center),
                            "finite_band_and_deposition_error_ceiling":digits(err_inputs),"Q_interval":[lo,hi]})
    assert certificate[0]["Q_interval"][0]>0>certificate[1]["Q_interval"][1]
    return certificate


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    source=json.loads((HERE/cfg["optical_source"]).read_bytes())
    assert (HERE/cfg["optical_budget"]).is_file() and source["mean_photons_per_polarization"]==.5
    optics=json.loads((HERE/cfg["mirror_inputs"]).read_bytes())
    reflect,absorb=optics["common_reflectance"],optics["common_absorptance"]
    p_abs,p_dark=reflect*absorb,reflect**3/2
    energy=cfg["central_absorbed_energy"]
    assert .27*cfg["hard_work_cap_in_thermal_units"] < cfg["energy_band"][0]
    assert .32*cfg["hard_work_cap_in_thermal_units"] > cfg["energy_band"][1]
    actual=integrate(energy,1,cfg)
    slow=integrate(energy,400,cfg)
    bounds=certified_windows(cfg)
    rows=[]
    for (a,b),cert in zip(cfg["windows"],bounds):
        q=actual[b][0]-actual[a][0]
        window=cert["Q_interval"]
        assert window[0]<q<window[1]
        rows.append({"window":[a,b],"bath_Q":digits(q),"area_inferred_Q":digits(actual[b][1]-actual[a][1]),
                     "end_relative_area":digits(actual[b][2]),"end_temperature_shift":digits(actual[b][4]),
                     "slow_mass_same_statics_Q":digits(slow[b][0]-slow[a][0]),
                     "all_launch_cov_bathQ_darkflag":digits(-p_abs*p_dark*q),
                     "all_launch_cov_interval":[digits(-p_abs*p_dark*window[1]),digits(-p_abs*p_dark*window[0])],
                     **cert})
    theta_eq=2*energy/(15+math.sqrt(225+8*energy))
    assert abs(15*theta_eq+2*theta_eq**2-energy)<1e-13
    return {"round":2452,"unit":"C*T0 for energies, A0 for area","p_absorb_second":p_abs,
            "p_receive_dark_given_registered_one_photon_launch":digits(p_dark),
            "eventual_bath_Q":digits(10*theta_eq),"eventual_relative_area_change":digits(2*theta_eq),
            "initial_optical_energy":energy,"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    raw=(json.dumps(compute(),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if opt.check or out.exists():
        assert out.read_bytes()==raw
    else:
        with out.open("xb") as f:
            f.write(raw)
    print("2452 primary",hashlib.sha256(raw).hexdigest()[:12])
