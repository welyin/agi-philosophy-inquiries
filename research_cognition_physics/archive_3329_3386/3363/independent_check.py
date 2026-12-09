"""Independent Fourier-space exchange line and common-parameter transfer checks."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


BASE=Path(__file__).resolve().parent


class Harmonics:
    def __init__(self, cutoff,t,u,v,f):
        modes=[(n,label) for n in range(-cutoff,cutoff+1)
               for label in (["S","D+"] if n%2==0 else ["D-"])]
        diag={"S":2*v,"D+":u+v,"D-":u-v}
        self.base=np.diag(np.array([n*f+diag[s] for n,s in modes],dtype=float))
        self.force=np.zeros_like(self.base)
        for a,(n,s) in enumerate(modes):
            for b,(m,r) in enumerate(modes[:a]):
                if n==m and {s,r}=={"S","D+"}:
                    self.base[a,b]=self.base[b,a]=-2*t
                if abs(n-m)==1 and {s,r}=={"D+","D-"}:
                    self.force[a,b]=self.force[b,a]=f/2
        energy,vectors=np.linalg.eigh(self.base)
        singlet=modes.index((0,"S"))
        self.branch=int(np.argmax(abs(vectors[singlet,:])))
        self.singlet=singlet
        exact=(2*v+u+v-math.hypot(u-v,4*t))/2
        assert abs(energy[self.branch]-exact)<2e-8

    def line(self,amplitude):
        return -np.linalg.eigvalsh(self.base+amplitude*self.force)[self.branch]

    def line_mass(self,amplitude):
        e,u=np.linalg.eigh(self.base+amplitude*self.force)
        return [float(-e[self.branch]),float(u[self.singlet,self.branch]**2),
                float(-u[:,self.branch]@self.force@u[:,self.branch])]

    def zero(self):
        lo,hi=.15,1.5
        assert self.line(lo)>0>self.line(hi)
        for _ in range(28):
            mid=(lo+hi)/2
            if self.line(mid)>0:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2


def t_from_zero(j,u,v,assisted):
    return math.sqrt((j+2*v)*(u+v+j))/2-assisted


def effective_calibration(cfg,color,scale):
    u=cfg["interaction_Hz"][color][0]
    v=scale*cfg["estimated_overlap_V_Hz"][color][0]
    assisted=scale*cfg["estimated_density_assisted_hopping_Hz"][color][0]
    return u,v,assisted


def calibrated_t(cfg,color,scale):
    u,v,a=effective_calibration(cfg,color,scale)
    return t_from_zero(cfg[color][0][1],u,v,a)


def comparison(cfg,scale,cutoff):
    t=calibrated_t(cfg,"red",scale)
    stats={"contact_scale":scale,"common_bare_t_Hz":t}
    for color in ["red","blue"]:
        u,v,delta=effective_calibration(cfg,color,scale)
        spec=Harmonics(cutoff,t+delta,u,v,cfg["drive_Hz"])
        data=cfg[color]
        lines=[spec.line(r[0]) for r in data]
        # Opposite Ramsey winding is known at the two phase-test settings. Index 3 has no measured sign.
        residual=[((abs(j)-abs(r[1])) if color=="blue" and i==3 else j-r[1])
                  for i,(j,r) in enumerate(zip(lines,data))]
        stats[color]={"predictions_Hz":lines,"driven_MAE_Hz":float(np.mean(np.abs(residual[1:]))),
                      "driven_RMSE_Hz":float(np.sqrt(np.mean(np.square(residual[1:])))),
                      "residual_at_K_point_4_Hz":residual[4],
                      "residual_at_K_point_6_Hz":residual[6]}
        if color=="blue":
            zero=spec.zero()
            stats[color]["zero_K"]=zero
            stats[color]["singlet_zero_sideband_weight_and_slope_Hz_per_K"]=spec.line_mass(zero)[1:]
    return stats


def uncertainty_nodes(cfg,contact):
    red_u,ur_err=cfg["interaction_Hz"]["red"]
    blue_u,ub_err=cfg["interaction_Hz"]["blue"]
    bound=cfg["near_resonant_hopping_Hz"]
    red_row=cfg["red"][0]
    low_j,high_j=red_row[1]-red_row[3],red_row[1]+red_row[2]
    def offsets(key,color):
        center,err=cfg[key][color]
        return (center-err,center+err) if contact else (0.,)
    d0,derr=cfg["bond_in_half_wavelengths"]
    pairs=set()
    k0=[]
    anchors=[]
    for j,ur,vr,ar in itertools.product([low_j,red_row[1],high_j],
                                         [red_u-ur_err,red_u,red_u+ur_err],
                                         offsets("estimated_overlap_V_Hz","red"),
                                         offsets("estimated_density_assisted_hopping_Hz","red")):
        t=t_from_zero(j,ur,vr,ar)
        if abs(t-bound[0])>bound[1]:
            continue
        for ub,vb,ab in itertools.product([blue_u-ub_err,blue_u,blue_u+ub_err],
                                          offsets("estimated_overlap_V_Hz","blue"),
                                          offsets("estimated_density_assisted_hopping_Hz","blue")):
            pairs.add((t+ab,ub,vb))
    for t_eff,ub,vb in sorted(pairs):
        spec=Harmonics(6,t_eff,ub,vb,cfg["drive_Hz"])
        z=spec.zero()
        for kscale in [1-derr/d0,1+derr/d0]:
            k0.append(z/kscale)
            anchors.append([spec.line(cfg["blue"][i][0]*kscale) for i in [4,6]])
    a=np.array(anchors)
    return {"distinct_operating_parameter_tuples":len(pairs),"blue_zero_selected_grid_range":[min(k0),max(k0)],
            "blue_K_0874_and_1311_lower_selected_grid_Hz":np.min(a,axis=0).tolist(),
            "blue_K_0874_and_1311_upper_selected_grid_Hz":np.max(a,axis=0).tolist()}


def run(cfg):
    mismatch=lambda eta:calibrated_t(cfg,"red",eta)-calibrated_t(cfg,"blue",eta)
    lo,hi=0.,1.
    assert mismatch(lo)<0<mismatch(hi)
    for _ in range(48):
        val=(lo+hi)/2
        if mismatch(val)>0:
            hi=val
        else:
            lo=val
    two_static=(lo+hi)/2
    rows=[comparison(cfg,s,9) for s in [0.,1.,two_static]]
    for s,ref in zip([0.,1.,two_static],rows):
        low=comparison(cfg,s,7)
        for color in ("red","blue"):
            assert max(abs(a-b) for a,b in zip(low[color]["predictions_Hz"],ref[color]["predictions_Hz"]))<2e-4
    ratio=cfg["bond_in_half_wavelengths"][1]/cfg["bond_in_half_wavelengths"][0]
    h=6.62607015e-34
    mass=cfg["K40_mass_u"]*cfg["atomic_mass_constant_kg"]
    distance=np.array(cfg["bond_in_half_wavelengths"])*cfg["lattice_laser_wavelength_nm"]*1e-9/2
    factor=h/(mass*4*math.pi**2*cfg["drive_Hz"])
    a_nm=[1e9*factor/(distance[0]+s*distance[1]) for s in [1,-1]]
    controls={}
    for color in ["red","blue"]:
        u,v,dt=effective_calibration(cfg,color,1.)
        spec=Harmonics(9,cfg["near_resonant_hopping_Hz"][0]+dt,u,v,cfg["drive_Hz"])
        controls[color]=[spec.line(j[0]) for j in cfg[color]]
    return {"red_only_calibrated_and_two_static_calibrated_models":rows,
            "published_central_parameters_extended_control_Hz":controls,
            "minimal_parameter_sensitivity":uncertainty_nodes(cfg,False),
            "extended_parameter_sensitivity":uncertainty_nodes(cfg,True),
            "shared_bond_relative_scale_halfwidth":ratio,
            "mirror_nm_per_nominal_K_length_only_interval":a_nm}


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
        assert math.isclose(a,b,abs_tol=2e-7,rel_tol=3e-9),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    result=run(data)
    target=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(target.read_text(encoding="utf8")))
        print("3363 independent Fourier doublets and cross-detuning comparison verified")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
