"""Two finite-gap cargo probes on the same Rosen observer and source menus."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pulse(x):
    x = np.asarray(x,dtype=float)
    out = np.zeros(x.shape)
    interior = (x>0)&(x<1)
    t = x[interior]*(1-x[interior])
    out[interior] = np.exp(1-1/(4*t))
    return out


def density(u,shifts):
    value=0.
    for shift in shifts:
        x=u-shift+2
        if 0<x<1:
            t=x*(1-x)
            df=math.exp(1-1/(4*t))*(1-2*x)/(4*t*t)
            value+=df*df
    return value


def geometry(a,shifts,grid):
    u=np.linspace(0,-4.1,round(4.1*grid)+1)
    values=np.empty((len(u),3))
    values[0]=[1,0,0]
    def deriv(t,state):
        r,v,_=state
        return np.array([v,-a*a*r*density(t,shifts)/36000,1/r**2])
    for k in range(len(u)-1):
        t=u[k]
        h=u[k+1]-t
        y=values[k]
        f=deriv(t,y)
        m=deriv(t+h/2,y+h*f/2)
        n=deriv(t+h/2,y+h*m/2)
        z=deriv(t+h,y+h*n)
        values[k+1]=y+h*(f+2*m+2*n+z)/6
    return u[::-1],values[::-1,2]


def overlaps(a,shifts,centers,kappa,energies,width,radius,grid,order):
    ugrid,eta=geometry(a,shifts,grid)
    nodes,weights=np.polynomial.legendre.leggauss(order)
    ball=weights*3*(1-nodes**2)/4
    timer=weights*15*(1-nodes**2)**2/16
    values=[]
    for center,shift in zip(centers,shifts):
        u=center+width*nodes
        tau=-np.log(-math.sqrt(2)*kappa*u)/kappa
        eta_c=np.interp(u,ugrid,eta)
        eta_b=eta_c[:,None]-radius*nodes/math.sqrt(2)
        u_b=np.interp(eta_b,eta,ugrid)
        mean=a*(pulse(u_b-shift+2)@ball)
        vals=np.exp(1j*np.outer(energies,tau))@(timer*mean)
        values.append(vals)
    return np.array(values).T


def calculate():
    cfg=read(HERE/"inputs.json")
    clock=read(HERE/cfg["old_clock"])
    meter_path=HERE/cfg["old_gaps"]
    meter=read(meter_path)
    cargo=read(meter_path.parent/meter["thermal_runs"])
    source=read(HERE/cfg["two_pulse_setup"])
    old=read(HERE/cfg["two_pulse_geometry"])
    unit=clock["old_physical_clock_units_per_field_time"]
    p0=cargo["cases"]["matched"]["low_probe_excited"]
    high_hot=cargo["cases"]["positive_temperature_hot"]["high_probe_excited"]+cargo["cases"]["positive_temperature_hot"]["Q_high"]/meter["gaps"][1]
    assert abs(cfg["high_input_p"]-high_hot)<1e-8 and abs(cfg["low_input_p"]-p0)<1e-8
    beta=math.log(2)/meter["gaps"][0]
    kappa=2*math.pi/beta*unit
    gaps=np.array(meter["gaps"])*unit
    a=source["amplitude"]
    shifts=source["pulse_time_shifts"]
    centers=cfg["pulse_centers"]
    width,radius=cfg["half_width_u"],cfg["conformal_ball_radius"]
    grid,order=cfg["rk_steps_per_unit"],cfg["quadrature_order"]
    A=overlaps(a,shifts,centers,kappa,gaps,width,radius,grid,order)
    fine=overlaps(a,shifts,centers,kappa,gaps,width,radius,2*grid,2*order)
    np.testing.assert_allclose(A,fine,atol=1e-10,rtol=0)
    old_one=overlaps(a,[0],[centers[-1]],kappa,gaps,width,radius,grid,order)
    np.testing.assert_allclose(A[:,1],old_one[:,0],atol=1e-11)
    c2=2*np.real(A[:,0]*np.conj(A[:,1]))
    spread=width+radius/math.sqrt(2)
    pulse_min=float(pulse(.5+spread))
    scalar_v_lower=1/(2*kappa**2*(abs(centers[0])+width))-radius/math.sqrt(2)
    assert scalar_v_lower>0 and spread<.5
    tau_span=math.log((abs(centers[0])+width)/(abs(centers[1])-width))/kappa
    lower=2*a*a*pulse_min**2*np.cos(gaps*tau_span)
    assert np.all(lower<c2) and min(lower)>0
    rmin=1-.008*a*a
    v_bound=3/(2*math.pi**2*radius**2*rmin**2)
    g=cfg["monopole_coupling"]
    q=2*math.sqrt(2)*g*(a+math.sqrt(v_bound))
    tail=q**3/(1-q*q)
    response_error=2*q*tail+tail*tail
    minimum_gain=g*g*lower-2*response_error
    p=np.array([cfg["low_input_p"],cfg["high_input_p"]])
    mixed_gain=(1-2*p)*g*g*lower-2*response_error
    assert min(mixed_gain)>0
    receipt_halfwidth=min(mixed_gain)/8
    required=math.log(8/cfg["simultaneous_failure"])/(2*receipt_halfwidth**2)
    n=3*10**34
    assert n>1.1*required
    return {"field_clock_kappa":kappa,"field_gaps":gaps.tolist(),
            "single_pulse_squared_source_responses":(abs(old_one[:,0])**2).tolist(),
            "one_shared_pulse_pair_response":(abs(A.sum(axis=1))**2).tolist(),
            "independent_pulse_pair_response":(np.sum(abs(A)**2,axis=1)).tolist(),
            "source_response_difference":c2.tolist(),"certified_second_order_lower":lower.tolist(),
            "affine_v_lower_in_tube":scalar_v_lower,"max_window_clock_separation_field":tau_span,
            "pointwise_variance_upper":v_bound,"dyson_q":q,"single_probability_error":response_error,
            "finite_up_or_down_click_gain_lower":minimum_gain.tolist(),
            "observed_mixed_cargo_occupancy_gain_lower":mixed_gain.tolist(),
            "one_menu_sampling_and_system_halfwidth_each":receipt_halfwidth,
            "simultaneous_trials_per_menu_sufficient":n,
            "unchanged_h0_two_pulse_B_Y_M":old["two_pulse_per_area_B_Y_M_at_endpoints"][0]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,int):
        return a==b
    return np.allclose(a,b,rtol=2e-8,atol=1e-30)


if __name__=="__main__":
    opts=argparse.ArgumentParser()
    opts.add_argument("--check",action="store_true")
    result=calculate()
    if opts.parse_args().check:
        assert same(result,read(HERE/"results.json"))
        print("2914 physical clock, scalar source contrast, finite coupling and old menus checked")
    else:
        print(json.dumps(result,indent=2))
