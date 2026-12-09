"""Bounds on the travel time of a lattice photon, using one observer's clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    eh,ehmax = cfg["observed_hard_energy_GeV"]
    el = cfg["soft_energy_upper_GeV"]
    z,dz = cfg["measured_host_redshift"]
    budgets = [np.diff(cfg["fermi_times_s_relative_to_GBM"]).item(),
               cfg["alternative_observer_time_budget_s"]]
    cosm = cfg["flat_FLRW"]
    h0 = cosm["H0_km_s_Mpc"]/cosm["Mpc_km"]
    def integral(order):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        y = 1+(z-dz)*(1+nodes)/2
        return float((z-dz)/(2*h0)*np.dot(weights,y*y/np.sqrt(cosm["omega_m"]*y**3+cosm["omega_lambda"])))
    scale = integral(64)
    assert math.isclose(scale,integral(24),rel_tol=2.e-14)
    bmin = min(cfg["tested_bandwidths_GeV"])
    # Bound a_obs/a_soft_obs < 1.001 over 15 s in the selected FLRW background.
    # Each inverse sine has slope at most this value on its observed interval.
    inverse_sine_slope=1/math.sqrt(1-(ehmax/(2*bmin))**2)
    pmax = inverse_sine_slope*ehmax*(1+z+dz)*1.001
    zfraction = 1-pmax**2/(24*bmin*bmin)
    red = cfg["hard_energy_redshift_fraction_lower"]
    assert zfraction>=red
    C = ((red*eh)**2-(math.pi*el)**2)/24
    D = cfg["local_equal_path_light_seconds"]
    def inverse_speed_excess(u):
        root=math.sqrt(1-u)
        return u/(root*(1+root))
    cases=[]
    for b in cfg["tested_bandwidths_GeV"]:
        slow = inverse_speed_excess((eh/b)**2/12)
        soft = inverse_speed_excess((el/b)**2/4)
        local = D*(slow-soft)
        cases.append({"B_GeV":b,"local_one_lightday_lower_s":local,
                      "light_days_needed_for_fermi_order":budgets[0]/local,
                      "light_days_needed_for_early_precursor_order":budgets[1]/local,
                      "cosmic_required_delay_plus_advance_s":C*scale/b**2})
    rng=np.random.default_rng(3687)
    worst=0.
    for _ in range(512):
        p=rng.uniform(-40,40,3)
        s=np.sin(p/(2*bmin))
        E=2*bmin*np.linalg.norm(s)
        velocity=bmin*np.sin(p/bmin)/E
        chi=np.sum(s**4)/np.sum(s**2)**2
        assert (1/3-1.e-14<=chi<=1+1.e-14 and
                velocity@p/np.linalg.norm(p)>=1-np.linalg.norm(p)**2/(6*bmin**2)-1.e-14)
        worst=max(worst,abs(1-velocity@velocity-chi*E**2/(4*bmin*bmin)))
    assert worst<2.e-15
    return {"background_integral_s":scale,"hard_energy_ratio_certified":zfraction,
            "cosmological_coefficient_GeV2":C,
            "necessary_min_B_GeV_in_budget_order":[math.sqrt(C*scale/dt) for dt in budgets],
            "observer_time_budgets_s":budgets,"bandwidth_cases":cases,
            "energy_velocity_identity_max_roundoff":worst}


def verify(a,b,key=None):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:verify(a[k],b[k],k)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):verify(v,w)
    else:
        np.testing.assert_allclose(a,b,rtol=1.e-12,atol=2.e-15 if key=="energy_velocity_identity_max_roundoff" else 0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=compute()
    if args.check:
        verify(values,json.loads((HERE/"results.json").read_bytes()))
        print("3687 exact velocity identity, arrival budgets and FLRW integral verified")
    else:
        print(json.dumps(values,indent=2,allow_nan=False))
