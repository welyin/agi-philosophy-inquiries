"""Check the physical swap instrument using a periodic resolvent and exact small-ring channels."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent

def read_cfg(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))

def moments(sites, spacing, axis, order):
    # Resolve the axis by its periodic decaying Green function. Integrate
    # K^(-1/2) = (2/pi) int_0^infinity (K+t^2)^(-1) dt, with t=tan(theta).
    n = sites[axis]
    others = [nsite for i, nsite in enumerate(sites) if i != axis]
    terms = [(2*np.sin(np.pi*np.arange(count)/count)/spacing)**2 for count in others]
    tangential = 1 + terms[0][:,None] + terms[1][None,:]
    u = 1/spacing**2
    vals, weights = np.polynomial.legendre.leggauss(order)
    accum = np.zeros(4)
    for val, weight in zip(vals, weights):
        theta = np.pi*(val+1)/4
        t = np.tan(theta)
        a = tangential + t*t + 2*u
        root = np.sqrt((tangential+t*t)*(tangential+t*t+4*u))
        r = 2*u/(a+root)
        gs = [(r**j + r**(n-j))/((1-r**n)*root) for j in (0,1,2)]
        g0,g1,g2 = gs
        k0 = (tangential+2*u)*g0-2*u*g1
        k1 = (tangential+2*u)*g1-u*(g0+g2)
        accum += weight/(4*np.cos(theta)**2)*np.array([v.mean() for v in (g0,g1,k0,k1)])
    return accum

def shape(sites, spacing):
    tab = np.array([moments(sites,spacing,axis,64) for axis in range(3)])
    check = np.array([moments(sites,spacing,axis,40) for axis in range(3)])
    assert np.max(abs(tab-check)) < 1e-11
    x0, xd, p0, pd = tab.T
    assert np.ptp(x0) < 1e-12 and np.ptp(p0) < 1e-11
    # Every fair independent exchange mask erases one half of each cross-site correlation.
    count = math.prod(sites)
    all_load = count*sum(xd)/spacing**2
    seam_load = 2*sites[0]*sites[1]*xd[2]/spacing**2
    purity = 1/(4*np.sqrt((x0*x0-xd*xd)*(p0*p0-pd*pd)))
    one_D = 2*(xd[1]-xd[0])/spacing**5
    # During restoration the generator is off-diagonal. The first change
    # of position variance is consequently quadratic in the short ramp time.
    cfg=read_cfg("inputs.json")
    eps=cfg["recouple_time_tau"]
    h=cfg["hubble_cap"]*(cfg["pointer_time_tau"]+eps)
    m_bound=math.exp(3*h)*(1+12*math.exp(2*h)/spacing**2)
    diag_tail=0.5*(m_bound*eps)**2*math.exp(m_bound*eps)
    off_cap=m_bound*eps*math.exp(m_bound*eps)
    dmean=(2*diag_tail+diag_tail**2)*x0[0]+off_cap**2*p0[0]
    stress_error=2/spacing**3*(4/spacing**2)*(math.exp(2*h)*dmean+2*math.expm1(2*h)*x0[0])
    if sites[0] == sites[1]:
        one_D = 0.0
    kappa=read_cfg("../2865/results.json")["dimensionless_einstein_coupling"]
    HJ_err=math.expm1(3*cfg["hubble_cap"]*eps)
    nominal=eps*kappa*one_D/2
    width=eps*kappa/2*(stress_error*(1+HJ_err)+abs(one_D)*HJ_err)+1e-59
    return {"recoupled_raw_pressure_halfwidth_m4":stress_error,
            "late_shear_interval_m":[nominal-width,nominal+width],
            "coordinate_bond":xd.tolist(), "momentum_bond":pd.tolist(),
            "all_load_two_fields_units_m":all_load, "seam_load_two_fields_units_m":seam_load,
            "one_field_initial_D_m4":one_D, "two_fields_read_D_m4":one_D,
            "two_site_parities":purity.tolist(), "directional_parity_difference":float(purity[0]-purity[1]),
            "local_swap_mean":float(1/(2*np.sqrt(x0[0]*p0[0])))}

def exact_masks():
    n = 6
    spacing = 0.25
    shift = np.roll(np.eye(n),1,axis=1)
    k = np.eye(n)+(2*np.eye(n)-shift-shift.T)/spacing**2
    eig, v = np.linalg.eigh(k)
    x = (v*(0.5/np.sqrt(eig)))@v.T
    p = (v*(0.5*np.sqrt(eig)))@v.T
    full_k, full_x = (np.kron(np.eye(2), a) for a in (k,x))
    h_ground = np.trace(k@x+p)
    def read(mask):
        order = np.arange(2*n)
        for i, do_swap in enumerate(mask):
            if do_swap:
                order[i],order[n+i] = order[n+i],order[i]
        return 0.5*np.trace(full_k@full_x[np.ix_(order,order)]) + np.trace(p)
    all_mean = np.mean([read(mask) for mask in itertools.product([0,1], repeat=n)])-h_ground
    seam_mean = (read([1,1,1,0,0,0])-h_ground)/2
    assert abs(all_mean-n*x[0,1]/spacing**2) < 1e-12
    assert abs(seam_mean-2*x[0,1]/spacing**2) < 1e-12
    return {"exact_all_masks":float(all_mean),"exact_one_seam_read":float(seam_mean)}

def calc():
    spec=json.loads((OLD/"2865/inputs.json").read_text(encoding="utf8"))
    rects=json.loads((OLD/"2857/inputs.json").read_text(encoding="utf8"))["rectangles_in_inverse_higgs_mass"]
    a = spec["initial_spacing_times_mass"]
    results = {key:shape([round(L/a) for L in rect+[spec["normal_length_in_inverse_mass"]]],a)
               for key,rect in rects.items()}
    D = results["narrow"]["directional_parity_difference"]
    assert abs(results["square"]["directional_parity_difference"])<1e-12 and D>1.8e-5
    # X_i=s_0(s_x-s_y) in [-2,2]; threshold halfway between the two means.
    results["pairs_each_shape_for_99pct_both"] = math.ceil(32*math.log(400)/D**2)
    results["explicit_six_site_two_copy_channel"] = exact_masks()
    return results

def equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
    if min(abs(x),abs(y)) < 1e-38:
        return math.isclose(x,y,rel_tol=1e-8,abs_tol=2e-61)
    return math.isclose(x,y,rel_tol=2e-9,abs_tol=2e-11)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc()
    f=HERE/"independent_results.json"
    if args.check:
        assert equal(result,json.loads(f.read_text(encoding="utf8")))
    else:
        f.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("2866 independent periodic resolvent and full exchange-mask checks passed")
