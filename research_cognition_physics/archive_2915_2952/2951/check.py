"""Coupled finite two-cargo block and quantized mechanical support, with norm and variational enclosures."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def load_model(cfg):
    spec=importlib.util.spec_from_file_location("prepared_frame",HERE/cfg["generator"])
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    old=json.loads((HERE/cfg["material"]).read_bytes())
    return m,old,m.apparatus(old)


def material_data(settings, anchor, corner, free):
    levels,residues,axes,weight,alpha,J,_,_=settings
    xy=-4*J*(axes[0]+axes[1])
    eps=xy-4*J*axes[2]
    B=-2*alpha*xy
    if free:
        curvature=float(B[0,0,0])
        return curvature,float(np.max(abs(B))),0.
    e=anchor["pair_energy"]
    vertex=float(np.sum(residues/(e-levels)))
    closed=float(np.sum(residues/(e-levels)**2))
    outside=weight*(vertex/(e-eps))**2
    norm=outside.sum()+closed
    curvature=(np.sum(outside*B)+closed*8*corner)/norm
    return float(curvature),max(float(np.max(abs(B))),8*corner),float(closed/norm)


def spectrum(cfg, I, K, B, Bnorm, gap, flat_error, corner, free):
    A=cfg["strain_halfwidth"]
    dtK=K*cfg["calibration_fraction_spring"]
    dtI=I*cfg["calibration_fraction_inertia"]
    lowI, highI=I-dtI,I+dtI
    deltaB=cfg["curvature_residual"]+(0 if free else 2*Bnorm*flat_error/(gap-flat_error))
    w=math.sqrt((K+B)/I)
    wlo=math.sqrt((K+B-dtK-deltaB)/highI)
    whi=math.sqrt((K+B+dtK+deltaB)/lowI)
    W=max(1.28,4*corner)+cfg["curvature_residual"]/2
    model_remainder=18*A**4
    gap_left=None if free else gap-2*flat_error-W*A*A-4*whi
    if not free:
        assert gap_left>.038
    schur=0. if free else (W*A*A)**2/gap_left
    sigma_max=1/math.sqrt(2*lowI*wlo)
    sigma_min=1/math.sqrt(2*highI*whi)
    d=cfg["cutoff_standard_deviations"]
    tail0=math.erfc(d/math.sqrt(2))
    tail1=tail0+2*d*math.exp(-d*d/2)/math.sqrt(2*math.pi)
    assert d*sigma_max<A
    tails=[p/(1-p)/(2*lowI*(A-d*sigma_max)**2) for p in (tail0,tail1)]
    lower=[(n+.5)*wlo-model_remainder-schur for n in (0,1,2,3)]
    upper=[(n+.5)*whi+model_remainder+tails[n] for n in (0,1)]
    assert upper[1]<lower[2] and lower[3]<4*whi
    physical=(lower[1]-upper[0],upper[1]-lower[0])
    readout=cfg["spectral_readout_width_per_line"]
    recorded=[physical[0]-readout,physical[1]+readout]
    distances=[math.sqrt(2*(upper[n]-lower[n])/(lower[n+2]-upper[n])) for n in (0,1)]
    dipole=sigma_min*(1-tail1)-A*sum(distances)
    assert dipole>.00020
    return dict(nominal_omega=w,shape_curvature_certified_error=deltaB,
                min_material_gap_after_perturbation=gap_left,quartic_uniform_bound=model_remainder,
                virtual_material_shift_bound=schur,wall_trial_level_errors=tails,mechanical_line_interval=list(physical),
                observable_line_interval=recorded,minimum_strain_dipole=dipole,upper_state_norm_errors=distances)


def difference(on,off):
    a=on["observable_line_interval"]; b=off["observable_line_interval"]
    return [a[0]-b[1],a[1]-b[0]]


def calculate(cfg):
    model,old,settings=load_model(cfg)
    I=cfg["frame_inertia_total"]
    K=old["registered_effective_frame_stiffness_in_energy_per_a_squared"]*old["linear_actuator_length_per_log_strain_in_a"]**2
    flat=12*old["single_bond_error_including_measured_length"]+old["other_full_endpoint_generator_error"]
    anchor=model.at(45,0.,0.,settings,old)
    gap=anchor["positive_binding"]
    cam=I-anchor["cell_frames_inertia_in_mass_a_squared"]*math.cosh(2*cfg["strain_halfwidth"])
    assert cam>0
    rows={}
    for name,lam,free in (("free",0,True),("length_only",0,False),("face_angle",1.5,False)):
        B,Bnorm,p=material_data(settings,anchor,lam,free)
        curv=spectrum(cfg,I,K,B,Bnorm,gap,flat,lam,free)
        at=model.at(45,cfg["force_test_strain"],lam,settings,old)
        rows[name]=dict(curvature=B,closed_weight_at_zero=p,
            signed_force_on_frame_minus_free_in_energy_per_stroke=0. if free else -at["extra_holding_force_times_stroke_length"],
            original_static_force_halfwidth=0. if free else at["conditional_force_halfwidth_times_stroke_length"],
            coupled_spectrum=curv)
    off=rows["free"]["coupled_spectrum"]
    for name in ("length_only","face_angle"):
        row=rows[name]
        row["differential_frequency_interval"]=difference(row["coupled_spectrum"],off)
        row["differential_frequency_nominal"]=row["coupled_spectrum"]["nominal_omega"]-off["nominal_omega"]
    assert rows["length_only"]["differential_frequency_interval"][1]<0
    assert rows["face_angle"]["differential_frequency_interval"][0]>0
    B,Bnorm,p=material_data(settings,anchor,1.5,False)
    alt=spectrum(cfg,I*(1+cfg["extra_inertia_fraction_in_competitor"]),K,B,Bnorm,gap,flat,1.5,False)
    alt_diff=difference(alt,off)
    assert alt_diff[1]<0
    return dict(settings=rows,old_flat_error=flat,old_flat_material_gap=gap,
                spring_energy_per_squared_strain=K,positive_additional_inertia_at_worst_endpoint=cam,
                even_reference_angular_resolution_from_finite_time=2*math.pi/cfg["readout_time"],
                reference_decay_quality_for_lifetime_at_least_window=off["nominal_omega"]*cfg["readout_time"],
                locked_extra_inertia_competitor_differential_interval=alt_diff)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif a is None:assert b is None
    else:assert math.isclose(a,b,rel_tol=1e-10,abs_tol=3e-14),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    opt=ap.add_mutually_exclusive_group(required=True)
    opt.add_argument("--check",action="store_true")
    opt.add_argument("--write",action="store_true")
    args=ap.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes()); data=calculate(cfg)
    path=HERE/"results.json"
    if args.write:path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        compare(data,json.loads(path.read_bytes()))
        print("2951: positive moving support; full quantum odd/even line, readout and rival verified")
