"""Site swap records and the spatial source of the same pair of finite scalar fields."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))

def evaluate(cfg, name, shape, old, box, kappa):
    a = box["initial_spacing_times_mass"]
    dims = np.rint(np.array(shape) / a).astype(int)
    count = math.prod(map(int, dims))
    vol = math.prod(shape)
    axes = np.meshgrid(*(np.cos(2*np.pi*np.arange(n)/n) for n in dims),
                       indexing="ij", sparse=True)
    omega = np.sqrt(1+sum(2*(1-c)/a**2 for c in axes))
    q0, p0 = float(np.mean(0.5/omega)), float(np.mean(0.5*omega))
    q1 = np.array([np.mean(c/(2*omega)) for c in axes])
    p1 = np.array([np.mean(c*omega/2) for c in axes])
    work = count*q1/a**2
    area = int(dims[0])*int(dims[1])
    seamwork = 2*area*q1[2]/a**2
    prob = 1/(4*np.sqrt((q0**2-q1**2)*(p0**2-p1**2)))
    assert 0 < np.min(prob) <= np.max(prob) < 1
    rho = old["initial_energy_density_over_m4"]
    d0 = old["initial_directional_pressure_difference_over_m4"]
    dafter = 2*d0+2*(work[0]-work[1])/vol
    assert math.isclose(dafter,d0,rel_tol=1e-10,abs_tol=1e-12)
    if name=="square":
        dafter = 0.0
    # Initially the two vacua are parked; the positive bank owns the stored inventory.
    bank = cfg["initial_bank_per_site_over_m"]
    h0 = math.sqrt(kappa*bank/(3*a**3))
    window, ramp = cfg["pointer_time_tau"], cfg["recouple_time_tau"]
    cap = cfg["hubble_cap"]
    logb = cap*(window+ramp)
    # Each comoving mode uses the canonical coordinate pair (Q,P) of the unit-mass cell.
    w2 = 1+12/a**2
    norm = max(math.exp(3*logb)*(1+(w2-1)*math.exp(2*logb)), math.exp(3*logb))
    cov_err = (q0+p0)*math.expm1(2*norm*ramp)
    metric_err = math.expm1(2*logb)
    # Total-variation bound on sums of covariance changes, then multiply by maximal symbol.
    diff_err = 2/a**3*(8/a**2)*(cov_err*(1+metric_err)+q0*metric_err)
    per_site_energy = math.exp(3*logb)*((p0+cov_err)+(1+(w2-1)*math.exp(2*logb))*(q0+cov_err))
    assert per_site_energy < bank and h0 < cap
    assert math.pi*2/window < bank
    rho_cap = (bank+per_site_energy)*math.exp(3*logb)/a**3
    assert h0+ramp*(3*kappa*rho_cap+3*cap**2) < cap
    # Smoothstep f=3x^2-2x^3 has time integral ramp/2; the volume integrating factor is positive.
    integrating_error = math.expm1(3*cap*ramp)
    shear_mid = kappa*dafter*ramp/2
    shear_pad = kappa*ramp/2 * (diff_err*(1+integrating_error) + abs(dafter)*integrating_error)
    if name == "square":
        shear_pad = 0.0
    half_log = old["initial_region_s2"]
    delta = float(prob[0]-prob[1])
    if name=="square":
        assert abs(delta)<1e-14
        delta=0.0
    return {"site_count":count,"q0":q0,"p0":p0,"nearest_q":q1.tolist(),"nearest_p":p1.tolist(),
            "seam_two_copy_cost_over_m":float(seamwork),"all_bonds_cost_by_axis_over_m":work.tolist(),
            "all_bonds_cost_over_m":float(work.sum()),"restored_field_energy_density_over_m4":2*rho+float(work.sum())/vol,
            "two_copy_initial_pressure_difference_over_m4":2*d0,"reset_pressure_difference_over_m4":dafter,
            "ramp_pressure_difference_error":diff_err, "post_read_shear_Hx_minus_Hy_over_m":[shear_mid-shear_pad,shear_mid+shear_pad],"restored_field_energy_per_site_upper_over_m":per_site_energy,
            "initial_loaded_H_over_m":h0,"half_box_product_mean":math.exp(-half_log),
            "nearest_swap_product_means":prob.tolist(),"directional_two_site_difference":delta}

def calculate():
    cfg=read("inputs.json")
    old=read(cfg["thermal_geometry"])
    geom=read(cfg["evolution"])
    kappa=old["dimensionless_einstein_coupling"]
    shapes=read(cfg["shape"])["rectangles_in_inverse_higgs_mass"]
    rows={name:evaluate(cfg,name,shape+[geom["normal_length_in_inverse_mass"]],
                        old["histories"][name],geom,kappa) for name,shape in shapes.items()}
    delta=rows["narrow"]["directional_two_site_difference"]
    assert delta>1e-5
    assert rows["narrow"]["ramp_pressure_difference_error"] < abs(rows["narrow"]["reset_pressure_difference_over_m4"])/100
    # A single trial value S0*Sx-S0*Sy lies in [-2,2]. Split the gap at its midpoint.
    samples=math.ceil(32*math.log(4/cfg["two_history_failure"])/delta**2)
    return {"histories":rows,"trials_per_shape_sufficient_for_two_neighbor_gap":samples}

def agrees(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(agrees(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(agrees(i,j) for i,j in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-38)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    z=calculate()
    dest=HERE/"results.json"
    if args.check:
        assert agrees(z,read("results.json"))
    else:
        dest.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(z["histories"]["narrow"]["all_bonds_cost_over_m"],z["trials_per_shape_sufficient_for_two_neighbor_gap"])
