"""Anisotropic scalar loop for a neutral two-tag Breit exchange in an actual box."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent


def shell(delta, a, lengths):
    kappa = (1-delta)*a
    p = np.ix_(*[2*np.pi*np.arange(n)/n for n in lengths])
    # Stable down to the massless endpoint: no subtraction of 1-O(delta).
    cminus = delta/(2*kappa[0])+sum(2*(ki/kappa[0])*np.sin(u/2)**2
                                    for ki,u in zip(kappa[1:], p))
    energy = 2*np.arcsinh(np.sqrt(cminus/2))
    return kappa, p, energy


def static_time_kernel(e, axis, mode, nt=None):
    f = np.roll(e,-mode,axis=axis)
    omega = (e+f)/2
    se, sf = np.sinh(e), np.sinh(f)
    answer = np.sinh((e-f)/2)**2/(np.tanh(omega)*se*sf)
    if nt is not None:
        n = np.exp(-nt*e)/(-np.expm1(-nt*e))
        nf = np.roll(n,-mode,axis=axis)
        denominator = 2*np.sinh(omega)*np.sinh((f-e)/2)
        thermal = np.empty_like(e)
        distinct = abs(denominator)>1e-12
        np.divide(2*(se*n-sf*nf),denominator,out=thermal,where=distinct)
        thermal[~distinct] = 2*(nt*n*(1+n)-n/np.tanh(e))[~distinct]
        answer += 2*n/np.tanh(e)+thermal
    return float(np.mean(answer))


def spatial_z_kernel(hops, pz, e, axis, mode):
    f = np.roll(e,-mode,axis=axis)
    se, sf = np.sinh(e), np.sinh(f)
    ratio = hops[3]/hops[0]
    contact = ratio*np.mean(np.cos(pz)/se)
    bubble = ratio**2*np.mean(np.sin(pz)**2*(np.cosh(e)+np.cosh(f))/(se*sf*(se+sf)))
    return float(contact-bubble)


def zero_temperature(delta, a, lengths, mode):
    hops,p,e = shell(delta,a,lengths)
    q = 2*math.pi*mode/np.array(lengths)
    hq = 2*np.sin(q/2)
    kt = static_time_kernel(e,2,mode)
    kxz, kyz = [spatial_z_kernel(hops,p[2],e,i,mode) for i in (0,1)]
    geom = (kxz/hq[0]**2)/(kyz/hq[1]**2)/(a[1]/a[2])-1
    volume = math.prod(lengths)
    transfer = -1/(volume*kt)
    m, ep = float(e[0,0,0]), float(e[0,0,mode//2])
    return {"box":list(lengths), "mass":m, "one_tag_energy_p":ep,
            "original_temporal_vertex_abs":2*hops[0]*math.sinh(ep),
            "external_state_residue":1/(2*hops[0]*math.sinh(ep)),
            "qz":q[2], "qz_over_m":q[2]/m,
            "raw_x_y_stiffness_double_ratio_minus_one":geom,
            "Ktt":kt, "N_signed_two_tag_matrix_element":transfer,
            "N_abs_matrix_element_over_m":abs(transfer)/m,
            "N_material_coordinates_charge_square":a[0]*a[3]*hq[2]**2/(math.sqrt(math.prod(a))*kt),
            "one_radian_doublet_time_per_N":1/(2*abs(transfer))}


def thermal(delta, a, lengths, mode, nt):
    hops,p,e = shell(delta,a,lengths)
    kt = static_time_kernel(e,2,mode,nt)
    occupation = np.exp(-nt*e)/(-np.expm1(-nt*e))
    toron = 2*nt*np.mean(occupation*(1+occupation))
    return {"Nt":nt,"mNt":float(e[0,0,0])*nt,"Ktt_q":kt,"Ktt_zero":toron,
            "static_kernel_inverted_over_NT_infinite":static_time_kernel(e,2,mode)/kt,
            "zero_mode_fractional_scale":2*hops[0]/(nt*math.prod(lengths)*delta*kt)}


def direct_four_sum(a):
    # Independent verification in the time direction on a small rectangular torus.
    delta, dims, nt, mode = .002122906975964291, (13,14,12), 19, 2
    hops,_,e = shell(delta,a,dims)
    f = np.roll(e,-mode,axis=2)
    value = 0.
    for t in 2*np.pi*np.arange(nt)/nt:
        ga = 1/(np.cosh(e)-np.cos(t))
        gb = 1/(np.cosh(f)-np.cos(t))
        value += np.mean(np.cos(t)*ga-math.sin(t)**2*ga*gb)/nt
    previous = static_time_kernel(e,2,mode,nt)
    assert math.isclose(value,previous,abs_tol=4e-13)
    return {"space":list(dims),"Nt":nt,"four_sum_Ktt":float(value),"time_summed_Ktt":previous}


def calculate(cfg):
    a = np.array(cfg["hopping_ratios_txyz"])/cfg["normalization_denominator"]
    mode = cfg["transfer_mode_integer"]
    core = cfg["core_box"]
    sets = []
    for target in cfg["geometry_targets"]:
        delta = target["delta"]
        sets.append({"target":target,
                     "zero_T":[zero_temperature(delta,a,lengths,mode) for lengths in cfg["spatial_boxes"]],
                     "thermal_core_box":[thermal(delta,a,core,mode,t) for t in cfg["finite_time_periods"]]})
    limit = []
    for delta in cfg["small_box_limits"]:
        s = zero_temperature(delta,a,core,mode)
        t = thermal(delta,a,core,mode,48)
        limit.append({"delta":delta,
                      "N_abs_matrix_element_over_m":s["N_abs_matrix_element_over_m"],
                      "raw_geometry_excess":s["raw_x_y_stiffness_double_ratio_minus_one"],
                      "leading_thermal_term_over_actual":t["zero_mode_fractional_scale"]})
    assert abs(limit[-1]["N_abs_matrix_element_over_m"]-1) < 3e-5
    assert abs(limit[-1]["leading_thermal_term_over_actual"]-1) < 1e-6
    assert abs(limit[-1]["raw_geometry_excess"]-(a[2]/a[1]-1)) < 5e-5
    return {"target_comparisons":sets,"fixed_core_box_critical_limits":limit,
            "finite_time_kernel_check":direct_four_sum(a)}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return float(f"{value:.10g}") if isinstance(value,float) else value


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=3e-8,abs_tol=2e-12)
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf-8"))
    output = clean(calculate(config))
    path = ROOT/"independent_results.json"
    if args.check:
        assert same(output,json.loads(path.read_text(encoding="utf-8")))
        print("3403 independent two-tag exchange and finite-window tests passed")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(output["fixed_core_box_critical_limits"],indent=2))
