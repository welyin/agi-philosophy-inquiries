"""Compare a paid recorded intervention and its idle setting on the same torus."""
import argparse
import json
import math
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent

def get(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))

def spectrum(shape, spacing, enabled):
    n = [round(length/spacing) for length in shape]
    axes = [4*np.sin(math.pi*np.arange(size)/size)**2/spacing**2 for size in n]
    x,y,z = np.meshgrid(*axes,indexing="ij",sparse=True)
    w = np.sqrt(1+x+y+z)
    qq,pp = 0.5/w,0.5*w
    if enabled:
        qq=(qq+np.mean(qq))/2
        pp=(pp+np.mean(pp))/2
    b=pp/w**2
    vol=math.prod(shape)
    def density(terms): return float(np.sum(terms))/vol
    dc=density((x-y)*(qq+b))
    at_restore=density(2*(x-y)*qq)
    return {"d0":dc, "at_restore":at_restore,
            "asym_norm":density(2*abs(x-y)*np.maximum(qq,b)),
            "y_norm":density(2*y*np.maximum(qq,b)),
            "osc_norm_over_w":density(abs((x-y)*(qq-b))/w)}

def calculate():
    cfg=get("inputs.json")
    old=get(cfg["pointer_menu"])
    old_results=get(cfg["prior_meter"])
    replica=get(cfg["replica_menu"])
    prior_labels=get(cfg["replica_results"])["histories"]
    grid=get(cfg["grid"])
    kappa=get(cfg["prior_source"])["dimensionless_einstein_coupling"]
    shapes=get(cfg["shapes"])["rectangles_in_inverse_higgs_mass"]
    kernel=run_path(str((HERE/cfg["pointer_menu"]).with_name("check.py")))["sine_moment"]
    T=old["T_in_inverse_mass"]
    Tstar=T*max(old["relative_window"])
    h=cfg["hubble_cap_over_mass"]
    A=h*Tstar
    k=old_results["dimensionless_lattice_wavenumber"]
    g=old_results["meter_coupling_over_m"]
    J2,J3=kernel(2),kernel(3)
    park=replica["pointer_time_tau"]+replica["recouple_time_tau"]
    spacing=grid["initial_spacing_times_mass"]
    summary={}
    for name,rect in shapes.items():
        shape=rect+[grid["normal_length_in_inverse_mass"]]
        V=math.prod(shape)
        mr=(4*k+old["pointer_rest_energy_over_mass"]+g)/V
        rho=replica["initial_bank_per_site_over_m"]/spacing**3+mr
        h0=math.sqrt(kappa*rho/3)
        rmax=rho*math.exp(6*A)
        hup=h0+Tstar*(3*kappa*rmax+3*h*h)
        assert hup<h and hup<replica["hubble_cap"]
        # Valid on the switch interval and afterwards. Work can be paid from the
        # clock; after recoupling its comoving balance is constant.
        assert prior_labels[name]["restored_field_energy_per_site_upper_over_m"] < replica["initial_bank_per_site_over_m"]-2*math.pi
        pair=kappa*rmax*math.exp(3*A)*Tstar**2
        K2=(math.sqrt(12)+math.sqrt(2))/2
        state_norm=2*K2*pair*(1+2*g*Tstar)
        menus={}
        for enabled in (False,True):
            spec=spectrum(shape,spacing,enabled)
            if name=="square":
                assert abs(spec["d0"])<1e-11
                spec["d0"]=0.0
            d0=spec["d0"]
            initial=prior_labels[name]["reset_pressure_difference_over_m4" if enabled else "two_copy_initial_pressure_difference_over_m4"]
            assert math.isclose(spec["at_restore"],initial,abs_tol=1e-11)
            # Separate direction-odd gradient coefficients from the common expansion.
            C=abs(d0)*math.expm1(4*A)+math.exp(4*A)*(2*mr*math.exp(6*A)+2*spec["y_norm"]*math.exp(10*A)*pair)
            L=spec["asym_norm"]*10*h*math.exp(14*A)
            # Once-integrated oscillatory source and missing DC during parking.
            rem=(0.5*math.exp(8*A)*(1+4*A)*spec["osc_norm_over_w"]+
                 math.exp(4*A)*abs(d0)*park)
            center=-k*kappa*d0*T**3*J2
            geom=k*kappa*(C*T**3*J2+L*T**4*J3/3+rem*T*T)
            B=k*kappa*((abs(d0)+C)*Tstar**3/6+L*Tstar**4/24+rem*Tstar**2/2)
            nonlinear=2*B**2*math.exp(2*B)
            timing=4*g*(Tstar-T)*B
            error=geom+2*state_norm+nonlinear+timing+1e-12
            interval=[0,0] if name=="square" else [center-error,center+error]
            menus["record" if enabled else "idle"]={**spec,"center":center,"source_error":geom,
                        "time_error":timing,"higher_order_error":nonlinear,"mean_interval":interval}
        summary[name]={"initial_H_over_m":h0,"H_bootstrap":hup,"max_axis_log_difference":pair,
                       "EM_state_norm_error":state_norm,"menus":menus}
    on=summary["narrow"]["menus"]["record"]["mean_interval"]
    off=summary["narrow"]["menus"]["idle"]["mean_interval"]
    gap=on[0]-off[1]-2*old["terminal_mean_read_error_per_menu"]
    assert gap>0 and on[0]>0 and off[0]>0
    label=prior_labels["narrow"]["directional_two_site_difference"]
    return {"histories":summary,"later_pointer_intervention_gap_after_terminal_allowances":gap,
            "same_trial_record_product_ideal_lower":label*on[0],
            "sufficient_tries_per_intervention":math.ceil(8*math.log(4/old["total_sampling_failure"])/gap**2)}

def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=4e-11,abs_tol=1e-23)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checked=parser.parse_args().check
    result=calculate()
    if checked:
        assert same(result,get("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(result["later_pointer_intervention_gap_after_terminal_allowances"])
