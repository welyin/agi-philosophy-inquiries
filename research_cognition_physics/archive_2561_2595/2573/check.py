"""JT raw finite-window rates for unknown energy populations, with a calibrated first moment."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rule(a, b, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (a+b)/2 + nodes*(b-a)/2, weights*(b-a)/2


def vertex_factor(t):
    return np.divide(t, np.sinh(t), out=np.ones_like(t), where=np.abs(t)>1.e-12)


def row(y, i, j, cfg, order, midpoint=False):
    h, tau = cfg["y_halfwidth"], cfg["duration_times_Eunit"]
    if midpoint:
        n = cfg["midpoint_certificate_cells"]
        z = j*j-h+(np.arange(n)+.5)*(2*h/n)
        weight = 2*h/n
    else:
        z, weight = rule(j*j-h, j*j+h, order)
    x, t = np.sqrt(np.asarray(y))[..., None], np.sqrt(z)
    s = (tau/(2*math.pi))*((z-j*j)-(np.asarray(y)[..., None]-i*i))
    # Normalized Hann amplitude sinc(s)/(1-s^2) at |s|<.003.
    kernel = vertex_factor((x+t)/2)*vertex_factor((x-t)/2)*(np.sinc(s)/(1-s*s))**2
    return np.sum(weight*np.sinh(t)*kernel, axis=-1)


def geometry_integral(x, h, alpha):
    low, high = math.sqrt(x*x-h), math.sqrt(x*x+h)
    def ant(z):
        return 2*math.exp(alpha*z)*(alpha*z-1)/(alpha*alpha)
    return ant(high)-ant(low)


def residual(first, following, group, h):
    a, b, c = group
    def pair(i,j,alpha):
        return geometry_integral(j,h,alpha)/geometry_integral(i,h,alpha)
    lo, hi = .5, 1.5
    assert pair(a,b,lo)<first<pair(a,b,hi)
    for _ in range(48):
        mid = (lo+hi)/2
        if pair(a,b,mid)<first:
            lo=mid
        else:
            hi=mid
    return math.log(pair(b,c,(lo+hi)/2)/following)


def bounded_error(x, eps, cfg, geometric=False, sharpen=False):
    h, T=cfg["y_halfwidth"], cfg["duration_times_Eunit"]
    xm, xp=math.sqrt(x*x-h), math.sqrt(x*x+h)
    m2=T*T*(1/12-1/(2*math.pi**2))
    floor=1-m2*(2*h)**2/2
    hann_first=2*m2*(2*h)/floor
    first=1/12+hann_first
    if sharpen:
        first=min(1/12,(1+1.02/6)/(4*xm))+hann_first
    hann_second=2*(m2/floor+(m2*(2*h)/floor)**2)
    second=first**2 + hann_second + 1/(48*xm)
    density_ratio=math.exp(1.5*(xp-xm)) if geometric else math.sinh(xp)/math.sinh(xm)
    density_slope=1.5/(2*xm) if geometric else 1/(2*xm*math.tanh(xm))
    mean_shift=h*h/3*density_ratio*density_slope
    remainder=second*h*h*(1+density_ratio/3)/2
    row_curvature_upper=first**2 + 1/(48*xm) - 2*m2*math.cos(h*T)
    if sharpen and row_curvature_upper < 0:
        remainder=(hann_second+1/(48*xm))*h*h/2
    relative=math.exp(2*h*first)*(first*(eps+mean_shift)+remainder)
    return -math.log1p(-relative)


def classify(group, cfg, order):
    h, w=cfg["y_halfwidth"],cfg["physical_narrow_preparation_width"]
    beta=cfg["beta_times_Eunit"]
    Z=math.sqrt(math.pi)*math.exp(1/(4*beta))/(2*beta**1.5)
    a,b,c=group
    assert max(math.sqrt(j*j+h)-math.sqrt(i*i-h) for i,j in [(a,b),(b,c)])<1.02
    def dimension(x):
        y, weights=rule(x*x-h,x*x+h,order)
        return float(weights @ np.sinh(np.sqrt(y)))
    nominal=residual(dimension(b)/dimension(a),dimension(c)/dimension(b),group,h)
    def trial(sign, narrow=False, midpoint=False):
        sides=[sign,-sign,sign]
        def receipt(i,j,side):
            edge=i*i+side*h
            if not narrow:
                return row(edge,i,j,cfg,order,midpoint)
            y, weights=rule(min(edge,edge-side*w),max(edge,edge-side*w),order)
            prob=weights*np.sinh(np.sqrt(y))*np.exp(-beta*y)
            return float((prob @ row(y,i,j,cfg,order))/np.sum(prob))
        rates=[receipt(i,j,sides[ind]) for i,j,ind in [(a,b,0),(b,a,1),(b,c,1),(c,b,2)]]
        first, following=rates[0]/rates[1], rates[2]/rates[3]
        return first,following,residual(first,following,group,h)
    ends=[trial(1),trial(-1)]
    mids=[trial(1,midpoint=True),trial(-1,midpoint=True)] if order==24 else ends
    assert np.max(np.abs(np.array(mids)-np.array(ends)))<1.e-9
    intervals=[trial(1,True),trial(-1,True)]
    source_yield=[]
    for x in group:
        pair=[]
        for side in [-1,1]:
            edge=x*x+side*h
            y, weights=rule(min(edge,edge-side*w),max(edge,edge-side*w),order)
            pair.append(float(weights @ (np.sinh(np.sqrt(y))*np.exp(-beta*y)))/Z)
        source_yield.append(pair)
    lips=(math.sqrt(c*c+h)-math.sqrt(b*b-h))/(math.sqrt(b*b-h)-math.sqrt(a*a+h))
    def loss(eps, geometric=False, sharpen=False):
        u,v,w2=[bounded_error(x,eps,cfg,geometric,sharpen) for x in group]
        return lips*(u+v)+v+w2
    # Include actual statistical and instrument errors separately in use.
    lo,hi=0.,h
    if loss(hi)>nominal:
        for _ in range(45):
            mid=(lo+hi)/2
            if loss(mid)<nominal:
                lo=mid
            else:
                hi=mid
        threshold=lo
    else:
        threshold=h
    bound0=loss(0)
    bound1=loss(cfg["checked_mean_accuracy_in_y"])
    tighter=loss(cfg["checked_mean_accuracy_in_y"],sharpen=True)
    alternate=loss(cfg["checked_mean_accuracy_in_y"],geometric=True,sharpen=True)
    separation=nominal-tighter-alternate
    assert separation>0
    unconstrained_geo=2*h*.084*2*(1+lips)
    def pure_geo(a0):
        return math.log(geometry_integral(b,h,a0)/geometry_integral(a,h,a0))
    assert pure_geo(.5)+4*h*.084<math.log(ends[0][0])
    assert pure_geo(1.5)-4*h*.084>math.log(ends[1][0])
    return {"x":group, "nominal_residual":nominal,
            "extreme_first_odds_second_odds_and_residual":ends,
            "narrow_subwindow_odds_and_residual":intervals,
            "per_Gibbs_launch_lower_upper_subwindow_yield":source_yield,
            "centered_mean_residual_error_bound":bound0,
            "imperfect_mean_residual_error_bound":bound1,
            "margin_after_imperfect_means":nominal-bound1,
            "sharper_disk_error_at_registered_mean_precision":tighter,
            "geometric_competitor_error_at_same_precision":alternate,
            "minimum_two_family_separation_after_both_preparations":separation,
            "any_energy_preparation_geom_competitor_error":unconstrained_geo,
            "sufficient_mean_half_error_ceiling_y":threshold}


def regularize(item):
    if isinstance(item,dict):
        return {k:regularize(v) for k,v in item.items()}
    if isinstance(item,(list,tuple)):
        return [regularize(v) for v in item]
    if isinstance(item,(float,np.floating)):
        return round(float(item),9)
    return item


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old=json.loads((HERE.parent/"2570"/"inputs.json").read_text(encoding="utf-8"))
    assert (cfg["x_centres"],cfg["y_halfwidth"],cfg["duration_times_Eunit"])==(
        old["sets_of_x_centres"],old["common_y_half_width"],old["window_clock_duration_times_E_unit"])
    groups=[classify(g,cfg,24) for g in cfg["x_centres"]]
    assert regularize(groups)==regularize([classify(g,cfg,36) for g in cfg["x_centres"]])
    assert all(g["margin_after_imperfect_means"]>0 for g in groups)
    assert groups[0]["extreme_first_odds_second_odds_and_residual"][0][2]>.105
    assert all(g["narrow_subwindow_odds_and_residual"][0][2]<0<g["narrow_subwindow_odds_and_residual"][1][2] for g in groups[1:])
    old_first=groups[0]["nominal_residual"]
    # A single Hermitian microscopic O: a frozen label splits only the 2<->3 pair.
    hidden=1-math.exp(-old_first)
    assert abs(old_first+math.log1p(-hidden))<1.e-14
    return regularize({"round":2573,"measured_in_experiment":False,"uses_unthinned_raw_transfers":True,
                      "sets":groups,"hidden_sector_fractional_strength_to_erase_low_holdout":hidden,
                      "simultaneous_three_means_Hoeffding_per_window":math.ceil(
                          2*cfg["y_halfwidth"]**2/cfg["checked_mean_accuracy_in_y"]**2*
                          math.log(6/cfg["failure_probability_three_means"]))})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=calculate()
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==out
    else:
        target.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("PASS 2573",hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()[:12])
