"""Anisotropic static relaxation and bulk acoustic tests using independent data."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE=Path(__file__).resolve().parent


def stiffness(parameters):
    c11,c12,c13,c14,c33,c44=parameters
    return np.array([[c11,c12,c13,c14,0,0], [c12,c11,c13,-c14,0,0],
                     [c13,c13,c33,0,0,0], [c14,-c14,0,c44,0,0],
                     [0,0,0,0,c44,c14], [0,0,0,0,c14,(c11-c12)/2]])*1e9


def piezo(parameters):
    e15,e22,e31,e33=parameters
    return np.array([[0,0,0,0,e15,-e22],[-e22,e22,0,e15,0,0],[e31,e31,e33,0,0,0]])


def voigt(n):
    x,y,z=n
    return np.array([[x,0,0],[0,y,0],[0,0,z],[0,z,y],[z,0,x],[y,x,0]])


def bounds(c,e,d0,ogi):
    # All printed parameter deviations may occur concurrently, without a covariance.
    dc=np.array(ogi["C_published_widths"])
    cbox=sum(abs(stiffness(b)) for b in np.diag(dc))
    radius=np.max(cbox.sum(axis=1))
    de=np.array(ogi["e_published_widths"])
    ebox=sum(abs(piezo(b)) for b in np.diag(de))
    out=[]
    for i in (0,2):
        shift=np.linalg.norm(ebox[i])
        ends=[]
        for sign in (1,-1):
            elastic=c+sign*radius*np.eye(6)
            s=np.linalg.inv(elastic)
            weight=np.sqrt(e[i]@s@e[i])
            slack=shift/np.sqrt(np.linalg.eigvalsh(elastic)[0])
            ends.append(d0[i]+max(0,weight-sign*slack)**2)
        out.append(ends)
    return np.array(out),radius


def calculate(d):
    o=d["ogi"]
    eps0=d["epsilon0_F_m"]
    c=stiffness(o["C_values"])
    e=piezo(o["e_values"])
    x,z=np.array(o["permittivity_S_fixed_pF_m"])*1e-12
    es=np.array([x,x,z])
    compliance=np.linalg.inv(c)
    increment=e@compliance@e.T
    assert np.linalg.eigvalsh(c)[0]>0 and np.linalg.eigvalsh(increment)[0]>0
    assert abs(increment[0,0]-increment[1,1])<1e-22
    et=np.diag(es)+increment
    select=[0,2]
    free=et.diagonal()[select]/eps0
    clamp=es[select]/eps0
    inc=free-clamp
    k=d["kushibiki"]
    observed=np.array(k["dielectric_axes_x_z_relative"])
    band,radius=bounds(c,e,es,o)
    test=d["capacitance_bridge"]
    empty=np.array(test["corrected_empty_cell_pF"])
    measured=np.array(test["corrected_material_capacitance_pF"])
    ideal_blank=eps0*np.array(test["nominal_plate_area_cm2"])*1e-4/(
        np.array(test["nominal_plate_thickness_mm"])*1e-3)*1e12
    velocity={}
    for i,axis in enumerate("XYZ"):
        n=np.eye(3)[i]
        l=voigt(n)
        q0=l.T@c@l
        coupling=n@e@l
        electric=np.outer(coupling,coupling)/(n@(es*n))
        vals=[]
        for loading in (q0,q0+electric):
            vals.append(np.sqrt(np.linalg.eigvalsh(loading)/k["density_kg_m3"][0]).tolist())
        velocity[axis]={"E_zero":vals[0],"bulk_no_free_charge":vals[1]}
    picks={"X_L":("X",2,2),"Y_QL":("Y",2,2),"Z_L":("Z",2,2),"Y_Xpolarized":("Y",0,1),
           "Z_T":("Z",0,0),"X_fast_T":("X",1,1)}
    checks={}
    for key,(axis,index,short_index) in picks.items():
        val=k["table_II_velocities_m_s"][key][0]
        v=velocity[axis]["bulk_no_free_charge"][index]
        short=velocity[axis]["E_zero"][short_index]
        checks[key]={"predicted_m_s":v,"target_m_s":val,"pred_minus_target_m_s":v-val,
                     "screened_pred_minus_target_m_s":short-val}
    assert abs(velocity["Y"]["bulk_no_free_charge"][0]-np.sqrt(c[5,5]/k["density_kg_m3"][0]))<1e-6
    dstrain=e@compliance*1e12
    base=d["strain_comparisons"]
    strain_prediction=dstrain[[0,1,2,2],[4,1,0,2]]
    yam=base["yamada"]
    y30=(np.array(yam["d_at_20C_in_1e_minus8_statC_dyn"])*0.333564095198
         *(1+(o["temperature_C"]-20)*np.array(yam["fractional_temperature_per_C"])))
    steps={}
    for label,raw in d["abarkan"]["reported_relative"].items():
        table=np.array(raw).reshape(2,2,2)
        change=table[:,0,0]-table[:,1,0]
        width=table[:,:,1].sum(axis=1)
        steps[label]={"measured_step":change.tolist(),"widths_sum":width.tolist(),
                      "free_pred_after_local_clamp_calibration":(table[:,1,0]+inc).tolist(),
                      "predicted_minus_measured_step":(inc-change).tolist()}
    return {"full_delta_relative_permittivity":(increment/eps0).tolist(),
            "strain_coefficient_pC_N":dstrain.tolist(),
            "strain_comparisons":{"Chen_pred_minus_data":(strain_prediction-base["chen"]["d_pC_N"]).tolist(),
                                  "Yamada_30C_pC_N":y30.tolist(),
                                  "Yamada_pred_minus_data":(strain_prediction-y30).tolist()},
            "same_composition_dielectric_steps":steps,
            "clamped_relative_X_Z":clamp.tolist(),"free_relative_X_Z":free.tolist(),
            "conditional_free_interval_X_Z":(band/eps0).tolist(),"C_spectral_radius_bound_GPa":radius/1e9,
            "kushibiki_free_pred_minus_data":(free-observed[:,0]).tolist(),
            "kushibiki_clamped_pred_minus_data":(clamp-observed[:,0]).tolist(),
            "scalar_relaxation_f_from_each_free_axis":((observed[:,0]-clamp)/inc).tolist(),
            "delta_if_drop_all_normal_shear_mixing":
                (np.diag(e@np.diag(1/np.diag(c))@e.T)[select]/eps0).tolist(),
            "cross_lab_capacitance":{"prediction_using_measured_empty_pF":(free*empty).tolist(),
                "residual_pF":(free*empty-measured).tolist(),"rounded_raw_ratios":(measured/empty).tolist(),
                "free_minus_reported_rel":(free-test["reported_relative_permittivity"]).tolist(),
                "ideal_geometric_blank_pF":ideal_blank.tolist(),
                "predicted_using_nominal_geometry_pF":(free*ideal_blank).tolist()},
            "bulk_velocities_m_s":velocity,"acoustic_holdouts":checks}


def pretty(x):
    if isinstance(x,dict):
        return {k:pretty(v) for k,v in x.items()}
    if isinstance(x,list):
        return [pretty(v) for v in x]
    return (round(x,7) or 0.) if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    result=pretty(calculate(data))
    path=BASE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
        print("3385 full 3m tensor, dielectric bridge and bulk velocity holdouts verified")
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
