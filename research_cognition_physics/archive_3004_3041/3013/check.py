"""Total conserved nucleon stress: external dispersive comparison and finite-q responses."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def density_integrals(d,lam,r):
    # f is the 3D Breit Fourier transform of D, r in GeV^{-1}.
    f=d*lam**3*np.exp(-lam*r)/(8*math.pi)
    return f,-lam*f,lam**2*f


def predictions(vals,cfg):
    dg,lg,dq,lq=vals
    terms=[(dg,lg),(dq,lq)]
    m,unit=cfg["phenomenological_physical_nucleon_mass_GeV"],cfg["hbar_c_GeV_fm"]
    # Hold physical mass fixed only for the explicit transfer to the physical nucleon.
    total=dg+dq
    integral=sum(d*l*l for d,l in terms)
    cap=cfg["end_of_registered_band_q2_GeV2"]
    part=sum(d*l*l*cap/(cap+l*l) for d,l in terms)
    out={"D_zero":total,"rtrace_squared_minus_renergy_squared_fm2":-3*total*(unit/m)**2,
         "integral_D_0_to_2_GeV2":part,"integral_D_0_to_inf_dipole_GeV2":integral,
         "fraction_integral_above_2":1-part/integral,
         "mechanical_radius_full_dipole_fm":unit*math.sqrt(6*total/integral)}
    for u in cfg["finite_q2_GeV2"]:
        d=sum(d/(1+u/l**2)**2 for d,l in terms)
        out[f"D_at_{u}"]=d
        out[f"trace_minus_energy_normalized_at_{u}"]=u*d/(2*m*m)
    return out


def alt(x):
    return x*(1-x)/(1+x)**5


def calc(cfg):
    names=["D_g","lambda_g_GeV","D_q","lambda_q_GeV"]
    vals=[cfg[k][0] for k in names]
    out=predictions(vals,cfg)
    points=[predictions(corner,cfg) for corner in itertools.product(*[
        [cfg[k][0]-cfg[k][1],cfg[k][0]+cfg[k][1]] for k in names])]
    # Radius is a ratio of weighted squared dipole scales. In the entire box
    # lg<lq; it is monotone in each scale and in each of the two positive weights.
    assert cfg["lambda_g_GeV"][0]+cfg["lambda_g_GeV"][1]<cfg["lambda_q_GeV"][0]-cfg["lambda_q_GeV"][1]
    bounds={k:[min(p[k] for p in points),max(p[k] for p in points)] for k in out if k!="fraction_integral_above_2"}
    dg,lg,dq,lq=vals
    unit,m=cfg["hbar_c_GeV_fm"],cfg["phenomenological_physical_nucleon_mass_GeV"]
    # Orthogonal nodes avoid the integrable pressure singularity of a dipole at r=0.
    t,w=np.polynomial.legendre.leggauss(128)
    r=40*(1+t)
    wt=w*40
    f,fp,fpp=[sum(v) for v in zip(density_integrals(dg,lg,r),density_integrals(dq,lq,r))]
    pressure=(fpp+2*fp/r)/(6*m)
    shear=-(fpp-fp/r)/(4*m)
    normal=pressure+2*shear/3
    expected_r2=out["mechanical_radius_full_dipole_fm"]**2
    np.testing.assert_allclose(np.sum(4*np.pi*wt*r*r*pressure),0,atol=2e-13)
    np.testing.assert_allclose(m*np.sum(4*np.pi*wt*r**4*pressure),dg+dq,atol=2e-11)
    np.testing.assert_allclose(np.sum(wt*r**4*normal)/np.sum(wt*r*r*normal)*unit**2, expected_r2,rtol=1e-12)
    assert normal.min()>0
    s=cfg["alternative_shape_scale_GeV2"]
    amplitude=cfg["alternative_shape_amplitude"]
    u=(1+t)/(1-t)
    np.testing.assert_allclose(np.dot(w*2/(1-t)**2,alt(u)),0,atol=1e-13)
    alternatives={}
    lo,hi=cfg["alternative_positive_force_dipole_scales_GeV"]
    avg_lambda2=out["integral_D_0_to_inf_dipole_GeV2"]/out["D_zero"]
    wh=(avg_lambda2-lo**2)/(hi**2-lo**2)
    assert 0<wh<1
    positive=predictions([out["D_zero"]*(1-wh),lo,out["D_zero"]*wh,hi],cfg)
    for k in ("D_zero","mechanical_radius_full_dipole_fm","rtrace_squared_minus_renergy_squared_fm2"):
        np.testing.assert_allclose(positive[k],out[k],atol=2e-13)
    for q2 in cfg["finite_q2_GeV2"]:
        change=amplitude*alt(q2/s)
        alternatives[str(q2)]={"D_shift":change, "trace_minus_energy_shift":q2*change/(2*m*m)}
    rr=cfg["trace_radius_fm_central_minus_plus"]
    re=cfg["energy_radius_fm_central_minus_plus"]
    inferred=rr[0]**2-re[0]**2
    inferred_box=[(rr[0]-rr[1])**2-(re[0]+re[2])**2,
                  (rr[0]+rr[2])**2-(re[0]-re[1])**2]
    rd=cfg["D_disp_central_minus_plus"]
    rm=cfg["mechanical_radius_fm_central_minus_plus"]
    # Correlations among published dispersive outputs are not tabulated here.
    joint_integral=6*rd[0]*(unit/rm[0])**2
    return {"lattice_central_transfer":out,"lattice_one_width_coordinate_boxes":bounds,
            "dispersive_holdout":{"squared_radius_difference_fm2":inferred,
                "squared_radius_difference_one_width_box":inferred_box,
                "D_from_rounded_radii":-inferred*m*m/(3*unit**2),
                "integrated_D_from_mechanical_radius_GeV2":joint_integral,
                "D_and_mechanical_radius_one_width_boxes":[[rd[0]-rd[1],rd[0]+rd[2]],[rm[0]-rm[1],rm[0]+rm[2]]]},
            "analytic_rival_shape":alternatives,
            "positive_normal_force_dipole_alternative":{"fraction_at_high_scale":wh,
                                                        "predictions":positive}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-11,rel_tol=2e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=calc(json.loads((HERE/"inputs.json").read_bytes()))
    fp=HERE/"results.json"
    if args.write:
        fp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    elif not same(data,json.loads(fp.read_bytes())):
        raise SystemExit("3013 stored pressure and external holdouts differ")
    else:
        print("3013 stress moments, finite momentum responses, external ranges and shape counterexample checked")
