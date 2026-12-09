"""Full-band occupations drive a passive, saturating mechanical polarization coordinate."""

import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD=json.loads((HERE/P["filled_wilson_sample"]).read_text(encoding="utf-8"))["samples"]
WILSON=runpy.run_path(str(HERE/P["same_electric_and_magnetic_ports"]))
K=P["K_empty"]
MU=P["reduced_mass"]
RS=P["saturation_length"]


class FilledSea:
    def __init__(self,n,m):
        axis=(np.arange(n)+.5)*math.pi/n
        x,y,z=np.ix_(axis,axis,axis)
        w_sines=[np.sin(v) for v in (x,y,z)]
        self.w=m+3-np.cos(x)-np.cos(y)-np.cos(z)
        self.squared_sines=sum(v*v for v in w_sines)
        e=np.sqrt(self.squared_sines+self.w**2)
        self.e=e
        self.mass=m
        self.nplus=float(np.mean(1-self.w/e))
        electric,m0,m1,m2,_=WILSON["soft"](x,y,z,m)
        self.electric_density=electric
        self.eps=float(np.mean(electric))
        self.mag=float(np.mean(m0+m1+m2))
        self.target_add=self.mag/(1+m)-self.eps
        if str(m) in OLD and n==P["positive_half_axis_meshes"][-1]:
            assert abs(OLD[str(m)]["electric"]-self.eps)<2.e-11
            assert abs(OLD[str(m)]["soft_M"]["1.0"]-self.mag)<2.e-11

    def ac(self,omega):
        return float(np.mean(self.electric_density/(1-(omega/(2*self.e))**2)))

    def static_load(self,x,lam):
        ratio=1+(x/RS)**2
        h=x*x/(2*ratio)
        hp=x/ratio**2
        shift=-lam*h/2
        new_w=self.w+shift
        new_e=np.sqrt(self.squared_sines+new_w**2)
        population=np.mean(1-new_w/new_e)
        # Use the difference of squares for stable blank subtraction at small x.
        sea_delta=-lam*h-2*np.mean(shift*(2*self.w+shift)/(new_e+self.e))
        return float(K*x-lam*hp*population),float(K*x*x/2+sea_delta)

    def longitudinal(self,stiff,p2):
        lo=math.sqrt(stiff/MU)
        hi=math.sqrt((stiff+p2/self.eps)/MU)
        assert hi<2*self.mass
        for _ in range(44):
            mid=(lo+hi)/2
            if (MU*mid*mid-stiff)*self.ac(mid)<p2:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2


def response(sea,lam,p2,period,constant_light_addition):
    stiffness=K-lam*sea.nplus
    clamped=math.sqrt(stiffness/MU)
    induced=p2/stiffness
    x=P["static_probe_X"]
    force,energy=sea.static_load(x,lam)
    delta=1.e-6
    difference=(sea.static_load(x+delta,lam)[1]-sea.static_load(x-delta,lam)[1])/(2*delta)
    assert abs(force-difference)<2.e-10
    hmax=RS**2/2
    gap_floor=2*(sea.mass-lam*hmax)
    global_margin=stiffness-2*lam**2*hmax/gap_floor
    assert global_margin>0
    drive=P["mechanical_force_for_linear_pulse"]
    phase=clamped*period
    displacement=drive*(1-math.cos(phase))/stiffness
    momentum=drive*math.sin(phase)/clamped
    work=drive*displacement
    assert abs(work-(momentum**2/(2*MU)+stiffness*displacement**2/2))<1.e-18
    total=sea.eps+induced
    return {"m":sea.mass,"n_upper_orbitals_per_original_cell":sea.nplus,
            "bare_epsilon":sea.eps,"bare_M":sea.mag,"old_target_squared_speed":1+sea.mass,
            "loaded_mechanical_stiffness":stiffness,"static_polarization_addition":induced,
            "total_epsilon":total,"total_M":sea.mag,"conditional_soft_squared_speed":sea.mag/total,
            "old_shared_constant_prediction_with_light_calibration":sea.mag/(sea.eps+constant_light_addition),
            "clamped_field_mechanical_frequency":clamped,
            "free_displacement_longitudinal_frequency":sea.longitudinal(stiffness,p2),
            "static_probe_required_force":force,"static_probe_external_work":energy,
            "uniform_and_inhomogeneous_global_quadratic_lower_stiffness":global_margin,
            "balanced_probe_after_one_light_period":{"time":period,"relative_displacement":displacement,
                  "momentum_of_positive_support":momentum,"momentum_of_negative_support":-momentum,
                  "net_external_work_to_quadratic_order":work}}


def evaluate(n):
    seas=[FilledSea(n,m) for m in P["masses_including_unfitted_middle"]]
    light,_,heavy=seas
    endpoint_ratio=light.target_add/heavy.target_add
    engineered=K*(endpoint_ratio-1)/(endpoint_ratio*light.nplus-heavy.nplus)
    designs={}
    for label,lam in (("one_mass_calibration",P["occupancy_coupling_first_device"]),
                      ("two_mass_design",engineered)):
        p2=light.target_add*(K-lam*light.nplus)
        assert p2>0
        period=2*math.pi*math.sqrt(MU/(K-lam*light.nplus))
        samples=[response(sea,lam,p2,period,light.target_add) for sea in seas]
        assert abs(samples[0]["conditional_soft_squared_speed"]-1.25)<2.e-13
        if label=="two_mass_design":
            assert abs(samples[-1]["conditional_soft_squared_speed"]-1.8)<2.e-13
        assert samples[-1]["conditional_soft_squared_speed"]>1.25
        designs[label]={"lambda":lam,"p_squared":p2,"p":math.sqrt(p2),"samples":samples}
    return {"positive_half_mesh":n,"devices":designs}


def finite_trajectory(m,period,steps):
    cfg=P["nonlinear_finite_test"]
    length=cfg["periodic_side"]
    ks=2*math.pi*np.arange(length)/length
    x,y,z=np.ix_(ks,ks,ks)
    transverse=np.sqrt(np.sin(x)**2+np.sin(y)**2+np.sin(z)**2).ravel()
    mass=(m+3-np.cos(x)-np.cos(y)-np.cos(z)).ravel()
    en=np.hypot(transverse,mass)
    sx=-transverse/en
    sy=np.zeros_like(en)
    sz=-mass/en
    lam=P["occupancy_coupling_first_device"]
    initial_x,initial_z=sx.copy(),sz.copy()
    coord=momentum=external_work=0.
    dt=period/steps
    observations=[]
    for driven,count in ((True,steps),(False,steps//4)):
        force=cfg["balanced_force"] if driven else 0.
        for _ in range(count):
            coord+=.5*dt*momentum/MU
            factor=1+(coord/RS)**2
            h=coord*coord/(2*factor)
            wz=mass-lam*h/2
            norm=np.hypot(transverse,wz)
            ux,uz=transverse/norm,wz/norm
            angle=2*norm*dt
            cosine,sine=np.cos(angle),np.sin(angle)
            dot=ux*sx+uz*sz
            parx,parz=ux*dot,uz*dot
            crossx,crossy,crossz=-uz*sy,uz*sx-ux*sz,ux*sy
            avgz=parz+(sz-parz)*sine/angle+crossz*2*np.sin(angle/2)**2/angle
            momentum+=dt*(force-K*coord+lam*coord/factor**2*(1+np.mean(avgz)))
            sx,sy,sz=(parx+(sx-parx)*cosine+crossx*sine,sy*cosine+crossy*sine,
                      parz+(sz-parz)*cosine+crossz*sine)
            coord+=.5*dt*momentum/MU
        if driven:
            external_work=force*coord
        h=coord**2/(2*(1+(coord/RS)**2))
        actual_sea=2*np.mean(transverse*(sx-initial_x)+mass*(sz-initial_z))-lam*h*(1+np.mean(sz))
        oscillator=.5*K*coord**2+momentum**2/(2*MU)
        residual=actual_sea+oscillator-external_work
        spin_error=np.max(abs(sx*sx+sy*sy+sz*sz-1))
        assert abs(residual)<8.e-12 and spin_error<2.e-11
        observations.append({"time":period*(1. if driven else 1.25),"X":coord,
                             "positive_plate_momentum":momentum,"sea_energy_change":float(actual_sea),
                             "bare_spring_plus_kinetic_energy":oscillator,
                             "total_external_work":external_work,"energy_ledger_error":float(residual)})
    return {"mass":m,"steps_during_pulse":steps,"observations":observations}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2.e-10,abs_tol=2.e-12)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result=[evaluate(n) for n in P["positive_half_axis_meshes"]]
    hold=result[-1]["devices"]["one_mass_calibration"]["samples"][0]["balanced_probe_after_one_light_period"]["time"]
    result[-1]["closed_finite_electronic_and_mechanical_trajectories"]=[
        finite_trajectory(m,hold,steps) for m in (.25,.8) for steps in P["nonlinear_finite_test"]["steps_per_drive"]]
    path=HERE/"results.json"
    if cli.parse_args().check:
        assert near(result,json.loads(path.read_text(encoding="utf-8")))
        print("3498 autonomous polarization, energy, and cross-mass checks passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
