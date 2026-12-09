"""Fixed-total-momentum two-body threshold and canonical charging work."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read(path):
    return json.loads((HERE/path).read_bytes())


def increasing_root(fun, low, high):
    assert fun(low)<0 and fun(high)>0
    for _ in range(65):
        mid=(low+high)/2
        if fun(mid)>0:
            high=mid
        else:
            low=mid
    return (low+high)/2


def triangles(c, order):
    nodes, weights=np.polynomial.legendre.leggauss(order)
    u=(nodes[:,None]+1)/2
    v=(nodes[None,:]+1)/2
    d1=2*np.sin(math.pi*u/2)**2
    d2=2*np.sin(math.pi*u*v/2)**2
    weight=u*weights[:,None]*weights[None,:]/4
    return (c*d1+d2,d1+c*d2),weight


def green_below(mesh, binding, hop):
    ds,wt=mesh
    return sum(float(np.sum(wt/np.sqrt((binding+4*hop*d)*(binding+4*hop*d+8*hop)))) for d in ds)


def threshold_integral_bounds(c, size):
    # Pointwise lower/upper integrands on a Duffy rectangle. The u^2
    # singularity was removed before taking endpoint values.
    grid=np.linspace(0,1,size+1)
    ulo,uhi=grid[:-1,None],grid[1:,None]
    vlo,vhi=grid[None,:-1],grid[None,1:]
    def a(u,v,cx,cy):
        return math.pi**2/2*(cx*np.sinc(u/2)**2+cy*(v*np.sinc(u*v/2))**2)
    result=np.zeros(2)
    for cx,cy in [(c,1),(1,c)]:
        lo_a, hi_a=a(uhi,vlo,cx,cy),a(ulo,vhi,cx,cy)
        lo_d, hi_d=ulo**2*a(ulo,vlo,cx,cy),uhi**2*a(uhi,vhi,cx,cy)
        result+=np.array([np.mean(1/np.sqrt(hi_a*(hi_d+2))),
                          np.mean(1/np.sqrt(lo_a*(lo_d+2)))])
    return result


def thermal_moments(eps, qlevels, weight, cfg, threshold):
    # The elastic entrance has uniform weight in the two-tag momentum basis.
    order=cfg["heat_series_order"]
    shift=cfg["positive_energy_shift"]
    scale=cfg["heat_spectral_scale"]
    bare=(shift-eps)/scale
    closed=(shift-qlevels)/scale
    assert min(bare.min(),closed.min())>0
    lower=min(eps.min(),qlevels.min())-math.sqrt(sum(weight))
    upper=max(eps.max(),qlevels.max())+math.sqrt(sum(weight))
    assert max(abs(shift-lower),abs(shift-upper))<scale
    # Only numerically identical levels are combined; carry their degeneracies.
    vals,count=np.unique(bare,return_counts=True)
    count=count/len(eps)
    gp,qp=np.ones(len(vals)),np.ones(len(closed))
    g,v=np.zeros(order),np.zeros(order)
    for k in range(order):
        g[k]=np.dot(count,gp)
        v[k]=np.dot(weight,qp)/scale**2
        gp*=vals
        qp*=closed
    kernel=np.r_[0.,0.,np.convolve(g,v)[:order-1]]
    delta=np.zeros(order+1)
    for k in range(2,order+1):
        delta[k]=k*kernel[k]+np.dot(kernel[2:k+1],delta[k-2::-1])
    out=[]
    for beta in cfg["inverse_temperatures"]:
        tail_log=(math.log(2*(len(eps)+len(qlevels)))+beta*(threshold-shift)
                  +(order+1)*math.log(beta*scale)-math.lgamma(order+2)
                  -math.log1p(-beta*scale/(order+2)))
        fac=math.exp(beta*(threshold-shift))
        dz=0.
        for k in range(1,order+1):
            fac*=beta*scale/k
            dz+=fac*delta[k]
        z0=float(np.sum(np.exp(-beta*(eps-threshold)))+np.sum(np.exp(-beta*(qlevels-threshold))))
        work=-math.log1p(dz/z0)/beta
        assert dz>0 and math.exp(tail_log)<1e-45
        out.append(dict(beta=beta,shifted_reference_Z=z0,shifted_delta_Z=dz,
                        finite_reversible_charging_work=work,log10_scaled_trace_tail_upper=tail_log/math.log(10)))
    return out


def calculate(cfg):
    old=read(cfg["material"])
    anchor=read(cfg["zero_momentum_setup"])
    spec=importlib.util.spec_from_file_location("mat",HERE/cfg["local_two_cargo"])
    mat=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mat)
    cargos,h,_,_=mat.build(2,cfg["layout"],old)
    assert cargos[0]==(0,0)
    h=h-h[0,0]*np.eye(len(h))
    states, vec=np.linalg.eigh(h[1:,1:])
    weight=abs(vec.T@h[0,1:])**2
    assert cfg["independent_internal_cluster_hop"]==0
    n,hop=cfg["each_tag_sites_per_axis"],cfg["single_particle_hop"]
    # The optical continuation across the seam has its physical plane-wave phase.
    assert math.isclose(n*old["mode"]/old["length"],round(n*old["mode"]/old["length"]))
    rows=[]
    for ell in cfg["total_momentum_indices_x"]:
        ka=2*math.pi*ell/n
        c=math.cos(ka/2)
        threshold=-4*hop*(2+c)
        assert threshold<states.min()
        def vertex(e,shift=0):
            return float(np.sum(weight/(e-states-shift)))
        mesh=triangles(c,cfg["threshold_quadrature_order"])
        ideal=green_below(mesh,0.,0.25)
        lo,hi=threshold_integral_bounds(c,cfg["threshold_enclosure_grid"])
        assert lo<ideal<hi
        def critical(integral):
            # Only the threshold below all Q poles is at issue.
            return increasing_root(lambda j: 1+integral*vertex(-4*j*(2+c))/(4*j),.083,.14)
        crit=critical(ideal)
        strength=-vertex(threshold)*ideal/(4*hop)
        interval=[-vertex(threshold)*z/(4*hop) for z in (lo,hi)]
        assert interval[0]>1 or interval[1]<1
        if strength>1:
            bind=increasing_root(lambda d: 1+green_below(mesh,d,hop)*vertex(threshold-d),0.,.4)
            finer=triangles(c,cfg["threshold_quadrature_order"]+24)
            assert abs(1+green_below(finer,bind,hop)*vertex(threshold-bind))<1e-12
        else:
            bind=0.
        indices=np.arange(n)
        axis=np.cos((2*indices-ell)*math.pi/n)
        perp=np.cos(2*math.pi*indices/n)
        eps=(-4*hop*(c*axis[:,None,None]+perp[None,:,None]+perp[None,None,:])).ravel()
        minimum=float(eps.min())
        def finite_gap_equation(d):
            return 1+float(np.mean(1/(eps-minimum+d)))*vertex(minimum-d)
        finite_binding=increasing_root(finite_gap_equation,1e-12,1.)
        finite_level=minimum-finite_binding
        inner=(vec@((vec.T@h[0,1:])/(finite_level-states)))
        outer_norm=vertex(finite_level)**2*np.mean(1/(finite_level-eps)**2)
        bound_norm=outer_norm+np.dot(inner,inner)
        # The closed list is the physical contact list with its open entrance removed.
        doubly_converted=inner[cargos[1:].index((1,1))]**2/bound_norm
        rival_shift=2*cfg["alternative_internal_cluster_axis_hop"]*(1-math.cos(ka))
        alt=-vertex(threshold,rival_shift)*ideal/(4*hop)
        rows.append(dict(axial_index=ell,Ka_over_pi=ka/math.pi,relative_twist_parity=ell%2,
                         infinite_open_bottom=threshold,criterion_at_bottom=strength,
                         criterion_certified_range=interval,critical_J=crit,
                         critical_J_integration_bracket=[critical(lo),critical(hi)],
                         infinite_binding_below_edge=bind,alternative_threshold_criterion=alt,
                         finite_open_bottom=minimum,finite_binding_below_finite_bottom=finite_binding,
                         finite_pair_ground=finite_level,
                         ground_closed_weight=float(np.dot(inner,inner)/bound_norm),
                         ground_four_negative_photon_probability=float(doubly_converted),
                         thermal=thermal_moments(eps,states,weight,cfg,threshold)))
    assert rows[0]["criterion_at_bottom"]<1<rows[1]["criterion_at_bottom"]
    assert rows[1]["alternative_threshold_criterion"]<1
    e=12*anchor["common_hopping_error"]+anchor["contact_after_common_energy_subtraction_error"]+anchor["whole_platform_other_operator_error"]
    error=2*e+cfg["work_meter_error_per_isotherm"]
    delta_beta=cfg["common_inverse_temperature_error"]
    dimension=n**3+len(states)
    errors=[error+math.log(dimension)*delta_beta/(beta-delta_beta)**2 for beta in cfg["inverse_temperatures"]]
    separation=[abs(a["finite_reversible_charging_work"]-b["finite_reversible_charging_work"])
                for a,b in zip(rows[0]["thermal"],rows[1]["thermal"])]
    assert separation[-1]>2*errors[-1] and all(x<2*y for x,y in zip(separation[:2],errors[:2]))
    return dict(sectors=rows,thermal_difference_abs=separation,operator_halfwidth=e,
                charging_work_halfwidth_by_temperature=errors,
                comparison_two_work_halfwidth_by_temperature=[2*x for x in errors])


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            compare(a,b)
    else:
        assert math.isclose(x,y,abs_tol=2e-10,rel_tol=1e-10),(x,y)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=calculate(read("inputs.json"))
    file=HERE/"results.json"
    if args.write:
        file.write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        compare(values,json.loads(file.read_bytes()))
        print("2944: moving threshold, twisted box, local heat trace and dark-center-motion alternative verified")
