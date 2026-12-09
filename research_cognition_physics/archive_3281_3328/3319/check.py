"""Use the fixed-charge solutions with a universal trace coupling and a cubic scalar."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def profile(state):
    old_r, u, v, omega = state
    h = old_r[0]
    r = np.r_[0., old_r, old_r[-1] + h]

    def regular_at_origin(values):
        return np.r_[(4*values[0]-values[1])/3, values, 0.]

    f = regular_at_origin(u/old_r)
    sig = regular_at_origin(v/old_r)
    df, ds = np.gradient(f, h), np.gradient(sig, h)
    df[0] = ds[0] = 0.
    kin = omega**2 * f**2
    grad = df**2 + ds**2/2
    pot = f**2*(1-sig)**2 + sig**2/2
    rho = kin + grad + pot
    minimal = 4*pot + 2*grad - 2*kin
    conformal = 2*f**2*(1-sig) + sig**2

    def moment(density):
        # Integral over each interval of the linearly interpolated density times r^2.
        lo, hi = r[:-1], r[1:]
        left = h*(lo**2/2 + lo*h/3 + h**2/12)
        right = h*(lo**2/2 + 2*lo*h/3 + h**2/4)
        assert np.allclose(left+right, (hi**3-lo**3)/3)
        return np.r_[0., np.cumsum(left*density[:-1] + right*density[1:])]

    return r, [(t, moment(t)) for t in (minimal, conformal)], moment(rho)[-1]


def coefficients(density, integral, radius, b):
    avg = np.full_like(radius, density[0]/3)
    np.divide(integral, radius**3, out=avg, where=radius>0)
    s = b*avg
    discriminant = 1+8*s
    assert min(discriminant)>0
    y = 2*s/(1+np.sqrt(discriminant))
    # z = pi'' / Lambda^3, from the differentiated flux; regular even at y=0.
    kr = 1+4*y
    z = (b*density-2*y-2*y**2)/kr
    kt = 1+2*(z+2*y)
    ka = 1+2*(z+y)
    return y, z, kr, kt, ka


def pair(states, cfg):
    cal, hold = [profile(s) for s in states]
    rcal = cfg["r_for_calibration_and_holdout"]
    f0 = cfg["calibration_fifth_force_over_unscreened"]
    ref = np.interp(rcal, cal[0], cal[1][1][1])/rcal**3
    b = (1-f0)/(2*f0**2*ref)
    rows = []
    for r, densities, total_energy in (cal, hold):
        (d0, i0), (dc, ic) = densities
        b_real = -3/(8*d0[0])
        b_kin = -1/(3*d0[0])
        s12_limit = b_real*np.interp(rcal,r,i0)/rcal**3
        y,z,kr,kt,ka = coefficients(dc,ic,r,b)
        f = 1/(1+2*y)
        # Estimate the leading feedback on the trace-coupled material. Outside the
        # box the tail of pi is bounded by the unscreened exterior integral.
        lam = cfg["lambda_squared"]
        mstar2 = cfg["mpl2"]/cfg["beta_squared"]
        slope_scale = 1/(lam*mstar2*b)
        potential_upper = slope_scale*(np.sum((r[1:]*y[1:]+r[:-1]*y[:-1])*np.diff(r)/2)
                                       + b*ic[-1]/r[-1])
        rows.append({"h":float(r[1]),"minimal_central_trace":float(d0[0]),
                     "conformal_central_trace":float(dc[0]),
                     "source_monopoles_over_energy":[float(i0[-1]/total_energy),
                                                      float(ic[-1]/total_energy)],
                     "b_upper_from_real_center":float(b_real),
                     "b_upper_from_positive_cubic_time_kinetic_at_center":float(b_kin),
                     "minimal_normal_branch_f_lower_at_calibration_radius":float(2/(1+math.sqrt(1+8*s12_limit))),
                     "central_minimal_discriminant_at_chosen_b":float(1+8*b*d0[0]/3),
                     "conformal_min_Kt_Kr_Kangular":[float(np.min(x)) for x in [kt,kr,ka]],
                     "abs_pi_over_Mstar_upper_box_plus_massless_tail":float(potential_upper),
                     "max_abs_laplacian_pi_over_Mstar_m2":float(slope_scale*max(abs(z+2*y))),
                     "points":[{"r":loc,"force_ratio":float(np.interp(loc,r,f)),
                          "c_radial_squared":float(np.interp(loc,r,kr/kt)),
                          "c_angular_squared":float(np.interp(loc,r,ka/kt)),
                          "angular_over_radial_speed_squared":float(np.interp(loc,r,ka/kr))}
                          for loc in cfg["probe_radii"]]})
    return {"b":float(b),"Lambda_over_m":(1/(b*cfg["lambda_squared"]*math.sqrt(mstar2)))**(1/3),
            "calibration_then_holdout":rows}


def run(cfg):
    spec = importlib.util.spec_from_file_location("profiles", HERE/cfg["profile_solver"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old_cfg = load_json(HERE/cfg["mesh_and_scales"])
    old = load_json(HERE/cfg["gravity_and_samples"])
    cfg = dict(cfg,lambda_squared=old_cfg["lambda_squared"],
               mpl2=old["T"]*cfg["induced_Mpl_species"]/6)
    states = [None,None]
    scans = []
    charges = [cfg[k] for k in ("calibration_bar_Q","heldout_bar_Q")]
    for size, intervals in old_cfg["radial_meshes"]:
        states = [mod.solve(q,size,intervals,state) for q,state in zip(charges,states)]
        scans.append(pair(states,cfg))
    last = scans[-1]
    for entry in last["calibration_then_holdout"]:
        assert max(abs(v-1) for v in entry["source_monopoles_over_energy"]) < 2e-5
        assert entry["central_minimal_discriminant_at_chosen_b"] < 0
        assert min(entry["conformal_min_Kt_Kr_Kangular"])>0
    for n in [0,1]:
        obs=lambda row: row["calibration_then_holdout"][n]["points"][2]["force_ratio"]
        assert abs(obs(last)-obs(scans[-2]))<1e-5
    return {"refinements":scans}


def compatible(a,b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(compatible(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return len(a)==len(b) and all(compatible(s,t) for s,t in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-7,abs_tol=2e-10)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=run(load_json(HERE/"inputs.json"))
    out=HERE/"results.json"
    if parser.parse_args().check:
        assert compatible(data,load_json(out))
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("3319 fixed-charge trace, screened force and characteristic directions verified")
