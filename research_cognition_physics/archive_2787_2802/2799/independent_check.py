"""Integrate each transverse geodesic-deviation mode directly in affine length."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def one_ray(frac, beam, setup, trial, edge):
    n = setup["initial_pairs_per_unit_volume"]
    dust = setup["extra_comoving_rest_energy_density_at_initial_cut"]
    kappa = setup["calibrated_kappa_in_field_units"]/setup["c0"]
    weights = np.array([1-frac,frac,0])
    e0 = math.sqrt(1-trial["com_beta"]**2)*np.array([
        trial[key][0] for key in ("cargo_out_Y_E_cpx_cpy","target_out_Y_E_cpx_cpy")])
    q = abs(trial["cargo_out_Y_E_cpx_cpy"][2])
    rest_square = e0**2-q*q
    screen = [i for i in range(3) if i != beam]
    h0 = math.sqrt(kappa*(dust+n*sum(e0))/3)

    def rhs(v):
        scales = np.exp(v[:3])
        volume = float(np.prod(scales))
        energy = np.sqrt(rest_square[:,None]+(q/scales)**2)
        rho = (dust+n*np.dot(weights,energy.sum(axis=0)))/volume
        p = n*weights*(q/scales)**2*(1/energy).sum(axis=0)/volume
        h = v[3:6]
        hdot = kappa*(p+(rho-sum(p))/2)-sum(h)*h
        ai = scales[beam]
        b, db = v[8:10],v[10:12]
        hp = h[screen]
        # The curvature eigenvalues refer to a parallel orthonormal screen.
        tidal_accel = (hdot[screen]+hp**2-h[beam]*hp)/ai**2
        mode_rate = db/b
        theta, anis = sum(mode_rate), mode_rate[0]-mode_rate[1]
        terms = np.array([kappa*(rho+p[beam])/ai**2, kappa*dust/(volume*ai**2),
                          kappa*p[beam]/ai**2, anis**2/2, theta**2/2])
        res = np.empty_like(v)
        res[:3], res[3:6] = h/ai, hdot/ai
        res[6:8] = [1/ai, 1/ai**2]
        res[8:10], res[10:12] = db, tidal_accel*b
        res[12:17], res[17:22] = v[17:22], (b[0]*b[1])*terms
        return res

    def advance(v, step):
        a=rhs(v)
        b=rhs(v+step*a/2)
        c=rhs(v+step*b/2)
        d=rhs(v+step*c)
        return v+(step/6)*(a+2*b+2*c+d)

    v=np.r_[np.zeros(3),np.full(3,h0),np.zeros(2),np.full(2,edge),
            np.full(2,h0*edge),np.zeros(10)]
    lam, dl, length = 0., 1/32, setup["receiver_comoving_distance"]
    while True:
        nxt=advance(v,dl)
        if nxt[7] >= length:
            break
        v=nxt
        lam+=dl
        assert lam < 2*setup["clock_length_window"]**2
    lo,hi=0.,dl
    for _ in range(42):
        mid=(lo+hi)/2
        if advance(v,mid)[7] < length:
            lo=mid
        else:
            hi=mid
    v=advance(v,(lo+hi)/2)
    lam+=(lo+hi)/2
    full, dust_term, pressure, shear, expansion=v[12:17]
    b=v[8:10]
    area=b[0]*b[1]
    deficit=edge**2*(1+2*h0*lam)-area
    assert abs(deficit-(full+shear-expansion)) < 3e-12
    np.testing.assert_allclose(b,edge*np.exp(v[:3])[screen],atol=1e-12,rtol=1e-12)
    return {"clock_at_receipt":v[6]/setup["c0"],"affine_at_receipt":lam,
            "screen_side_lengths":b.tolist(),"area_at_receipt":area,
            "complete_weighted_source_times_kappa":full,"source_dust":dust_term,
            "longitudinal_pressure_part_included_in_source":pressure,
            "integrated_shear":shear,"integrated_expansion_squared_over_two":expansion,
            "major_to_minor_side":max(b)/min(b),"area_endpoint_deficit":deficit}


def run():
    cfg=read(BASE/"inputs.json")
    setup_path=BASE/cfg["source_model"]
    setup=read(setup_path)
    release=read(setup_path.parent/setup["release"])
    trial=next(x for x in release["trials"] if x["trial"] == setup["input_trial"])
    main=read(BASE/"results.json")["by_p_and_axis"]
    out={}
    worst=0.
    for p in cfg["program_fractions_y"]:
        out[str(p)]={}
        for axis,label in enumerate(cfg["axis_labels"]):
            ray=one_ray(p,axis,setup,trial,cfg["initial_screen_side"])
            other=main[str(p)][label]
            for key, value in ray.items():
                error=float(np.max(abs(np.array(value)-np.array(other[key]))))
                worst=max(worst,error)
                assert error < 5e-10
            out[str(p)][label]=ray
    pure=out["1.0"]
    assert pure["x"]["integrated_shear"] > 1.9824e-10
    assert pure["x"]["major_to_minor_side"]-1 > 8.0417e-5
    assert pure["y"]["longitudinal_pressure_part_included_in_source"] > 1.4791e-5
    assert pure["y"]["integrated_shear"] < 1e-24
    assert pure["x"]["longitudinal_pressure_part_included_in_source"] == 0
    assert min(x["source_dust"] for row in out.values() for x in row.values()) > 0.0010519
    for original,swapped in zip("xyz","yxz"):
        a=out["0.75"][original]
        b=out["0.25"][swapped]
        np.testing.assert_allclose(sorted(a["screen_side_lengths"]),sorted(b["screen_side_lengths"]),
                                   atol=1e-12,rtol=1e-12)
        for key in ("area_at_receipt","source_dust","integrated_shear","area_endpoint_deficit"):
            np.testing.assert_allclose(a[key],b[key],atol=1e-13,rtol=1e-13)
    return {"max_discrepancy_with_main":worst,"affine_sachs_results":out}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    result=run()
    path=BASE/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        old=read(path)["affine_sachs_results"]
        for p,axes in result["affine_sachs_results"].items():
            for axis,row in axes.items():
                for key,val in row.items():
                    np.testing.assert_allclose(val,old[p][axis][key],atol=3e-12,rtol=2e-10)
    print(json.dumps({"max_discrepancy_with_main":result["max_discrepancy_with_main"],
                      "pure_x":result["affine_sachs_results"]["1.0"]["x"]}))
