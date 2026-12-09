"""Recover finite-box equilibrium charging work from the same elastic contact as round 2941."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def station(cfg):
    spec = importlib.util.spec_from_file_location("double_loading",HERE/cfg["contact_script"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, read(cfg["source"])


def pole_sum(z,levels,weights):
    delta = z-levels
    return np.sum(weights/delta), -np.sum(weights/delta**2)


def box(cfg,n,h,states,beta,scale,j):
    # The open chain is centered at a physical site; all even sine modes have zero amplitude there.
    m = np.arange(1,n+1)
    eps = -2*j*np.cos(math.pi*m/(n+1))
    active = eps[::2]
    guide_levels = np.add.outer(active,active).ravel()
    guide_weights = np.full(len(guide_levels),(2/(n+1))**2)
    internal, entrance = h[1:,1:], h[1:,0]
    el,ev = np.linalg.eigh(internal)
    optical_weights = abs(ev.conj().T@entrance)**2
    Zguide = np.exp(-beta*eps).sum()**2
    Z0 = Zguide+np.exp(-beta*el).sum()
    radius = cfg["contour_radius"]
    assert radius > 4*j+np.linalg.norm(h,2)
    def contour(order):
        accum = np.zeros(2,complex)
        for z in radius*np.exp(2j*math.pi*(np.arange(order)+.5)/order):
            G,dG = pole_sum(z,guide_levels,guide_weights)
            v,dv = pole_sum(z,el,scale**2*optical_weights)
            dlog = -(dG*v+G*dv)/(1-G*v)
            weighted = np.exp(-beta*z)*z*dlog
            accum += [weighted,z*weighted]
        assert np.max(abs(accum.imag/order)) < 1e-9
        return accum.real/order
    delta, energy_trace_delta = contour(cfg["quadrature_samples"])
    assert np.allclose([delta,energy_trace_delta],contour(2*cfg["quadrature_samples"]),atol=2e-10,rtol=3e-11)
    # The ratio of full determinant to reference counts every matched pole; additive dark levels cancel in delta.
    def work(reference):
        return float(-math.log1p(delta/reference)/beta)
    odd_vectors = []
    for ix,(a,b) in enumerate(states[1:]):
        if a<b:
            col = np.zeros(len(el))
            col[ix] = 1/math.sqrt(2)
            col[states[1:].index((b,a))] = -1/math.sqrt(2)
            odd_vectors.append(col)
    odd=np.array(odd_vectors).T
    odd_energies=np.linalg.eigvalsh(odd.T@internal@odd)
    assert np.linalg.norm(odd.T@entrance)<1e-13
    extra=np.exp(-beta*cfg["thermal_dark_level"])
    return {"reference_Z":float(Z0),"contact_increase_Z":float(delta),"energy_trace_change":float(energy_trace_delta),
            "equilibrium_work_on":work(Z0), "conditional_on_no_odd_locked_levels":work(Z0-np.exp(-beta*odd_energies).sum()),
            "with_one_additional_dark_level":work(Z0+extra),"absolute_work_change_dark":work(Z0+extra)-work(Z0)}


def calculate(cfg):
    mod,old=station(cfg)
    guide=read(cfg["guide_calibration"])
    out={}
    for name in ("hard","separate","harmonic"):
        st,h,_,_=mod.build(2,name,old)
        h-=np.eye(len(h))*h[0,0]
        rows=[]
        x=cfg["training_energy"]
        Q,b=h[1:,1:],h[1:,0]
        unscaled=float(b@np.linalg.solve(x*np.eye(len(b))-Q,b))
        for scale in cfg["coupling_scales"]:
            for n in cfg["site_counts"]:
                by_temp=[box(cfg,n,h,st,beta,scale,guide["J"]) for beta in cfg["inverse_temperatures"]]
                rows.append({"box_sites_per_guide":n,"entrance_leg_scale":scale,"vertex_at_training_energy":scale**2*unscaled,
                             "temperatures":by_temp,"hot_minus_cold_work":by_temp[0]["equilibrium_work_on"]-by_temp[1]["equilibrium_work_on"]})
        out[name]=rows
    return {"layouts":out,"single_isotherm_halfwidth":2*cfg["conditional_operator_error"]+cfg["per_isotherm_other_work_error"],
            "two_temperature_halfwidth":4*cfg["conditional_operator_error"]+2*cfg["per_isotherm_other_work_error"]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=2e-10,rel_tol=1e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write",action="store_true")
    modes.add_argument("--check",action="store_true")
    options=parser.parse_args()
    result=calculate(read("inputs.json"))
    path=HERE/"results.json"
    if options.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        compare(result,read("results.json"))
        print("2942: finite elastic resolvents and thermodynamic charging work verified.")
