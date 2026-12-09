"""Exact energy-measurement and coherent tests on the same 3249 exchange block."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(here, name):
    return json.loads((here/name).read_bytes())


def matrix(e, d, j):
    return np.array([[0.0, j], [j, d+e]])


def gibbs(values, beta):
    weights = np.exp(-beta*(values-values.min()))
    return weights/weights.sum()


def evolution(e, d, j, t):
    val, vec = np.linalg.eigh(matrix(e,d,j))
    return (vec*np.exp(-1j*val*t))@vec.T


def positive_work(e, d, j, beta):
    en0, v0 = np.linalg.eigh(matrix(0,d,j))
    en1, v1 = np.linalg.eigh(matrix(e,d,j))
    p0 = gibbs(en0,beta)
    p = (abs(v1.T @ v0)**2) * p0[None,:]
    w = en1[:,None] - en0[None,:]
    return w,p,(v0*p0)@v0.T


def describe(e, d, j, beta, t, short):
    w, p, rho = positive_work(e,d,j,beta)
    h0=matrix(0,d,j)
    h1=matrix(e,d,j)
    u0=evolution(0,d,j,t)
    u1=evolution(e,d,j,t)
    z = np.sum(p*np.exp(-1j*t*w))
    assert abs(z - np.trace(u1@rho@u0.conj().T)) < 2e-13
    shifted = u1@rho@u1.conj().T
    flag = rho[1,1]
    mean = np.sum(p*w)
    variance = np.sum(p*(w-mean)**2)
    assert np.isclose(mean,e*flag) and np.isclose(variance,e**2*flag*(1-flag))
    limits = np.linalg.eigvalsh(h0),np.linalg.eigvalsh(h1)
    if beta == 0:
        df=e/2
    else:
        df=-math.log(np.sum(p*np.exp(-beta*w)))/beta
        ratio=sum(np.exp(-beta*limits[1]))/sum(np.exp(-beta*limits[0]))
        assert np.isclose(df,-np.log(ratio)/beta)
    off_work=-e*shifted[1,1].real
    full=float(np.trace(h0@(shifted-rho)).real)
    assert abs(full-mean-off_work) < 1e-12 and full > -1e-12
    short_z=np.sum(p*np.exp(-1j*short*w))
    diamond_half=abs(short_z-np.exp(-1j*mean*short))/2
    assert diamond_half <= variance*short**2/4+1e-14
    return {"thermal_on_probability":flag,"free_energy_change":df,"static_rate_for_gap":df/e,
            "positive_measurement_outcomes":[{"work":v,"probability":n} for v,n in zip(w.ravel(),p.ravel())],
            "quench_mean_work":mean,"quench_work_variance":variance,
            "dissipated_work_in_forward_quench":mean-df,
            "modulus":abs(z),"coherence_after_removing_half_speed":[(z*np.exp(1j*e*t/2)).real,
                                                                    (z*np.exp(1j*e*t/2)).imag],
            "best_phase_bell_fidelity":(1+abs(z))/2,
            "trace_distance_to_thermal_free_energy_phase_channel":abs(z-np.exp(-1j*df*t))/2,
            "short_half_diamond_to_mean_work_phase":diamond_half,
            "short_analytic_upper_bound":variance*short**2/4,
            "off_work_after_hold":off_work,"cycle_work_and_reset_heat_to_bath":full}


def run(cfg):
    prior=(HERE/cfg["stationary_model"]).resolve()
    params=read(prior.parent,prior.name)
    source=read(prior.parent,params["exchange_material"])
    gap=read(prior.parent,params["comparison_material"])
    a=gap["holdout_detuning"]
    b=max(gap["calibration_added_detunings"])
    unit=math.tau*source["hbar"]/source["length"]
    d=(unit**2*(source["positive_beam_mode"]-source["negative_beam_mode"])
       *params["prepared_momentum_mode"]/source["support_mass"])
    j=source["origin_resonant_half_gap"]
    D=lambda e: np.hypot(d+e,2*j)
    t=math.pi/(D(b)-D(0))
    axis_dot=(4*j*j+d*(d+b))/(D(0)*D(b))
    records={}
    for beta in cfg["inverse_temperatures"]:
        pack={name:describe(e,d,j,beta,t,cfg["short_time"]) for name,e in [("A",a),("B",b)]}
        _,_,rho=positive_work(0,d,j,beta)
        cond=lambda x,y: np.trace(evolution(x,d,j,t)@rho@evolution(y,d,j,t).conj().T)
        solo=cond(a,0); awake=cond(a+b,b)
        difference=abs(solo-awake)
        pack["A_with_B_up_same_initial_switch"]={"visibility":abs(awake),
               "complex_coherence":[awake.real,awake.imag],"difference_to_A_with_B_down":difference,
               "common_random_time_minimum_worst_half_diamond":difference/4}
        records[str(beta)]=pack
    inf=records["0.0"]["B"]
    assert inf["modulus"] <= (1-axis_dot)/2+1e-12
    jmin=j-source["origin_half_gap_error"]
    delta_uncert=2*source["origin_half_gap_error"]+source["net_differential_detuning_error"]
    robust=(b**2/(16*jmin**2) + t*delta_uncert/2 +
            (D(b)-D(0)+delta_uncert)*source["clock_time_error"]/2)
    return {"round":3251,"clock_gaps":[a,b],"nominal_detuning":d,"hold_time":t,
            "beat_visibility_ceiling":(1-axis_dot)/2,
            "common_J_delta_time_tolerance_ceiling":robust,"thermal_runs":records}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return 0.0 if abs(x)<1e-14 else float(format(x,".11g"))
    return x


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=tidy(run(read(HERE,"inputs.json")))
    out=HERE/"results.json"
    if check:
        def equal(x,y):
            if isinstance(x,dict):
                return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
            if isinstance(x,list):
                return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
            return math.isclose(x,y,abs_tol=1e-13,rel_tol=1e-9)
        assert equal(result,json.loads(out.read_bytes()))
        print("3251 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
