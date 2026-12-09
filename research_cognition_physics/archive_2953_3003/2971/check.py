"""Four independent physical Coulomb interactions, parity transduction and free pointer error."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def compute(cfg):
    ref=json.loads((HERE/cfg["old_source"]).read_bytes())[cfg["old_stage"]]
    c,d,z=[cfg[k] for k in ["coulomb_energy_length_C","dipole_endpoint_separation_d","longitudinal_center_offset_z"]]
    rad=cfg["endpoint_insulating_ball_radius"]
    terms=[(1,z),(1,z),(-1,z+d),(-1,z-d)]
    assert 2*rad<min(b for _,b in terms) and 2*rad<d
    def kernel(x,order):
        res=[]
        for s,b in terms:
            r=math.hypot(x,b)
            value=[1/r,-x/r**3,(2*x*x-b*b)/r**5][order]
            res.append(c*s*value)
        return math.fsum(res)
    lo,hi=cfg["zero_bracket"]
    assert kernel(lo,0)<0<kernel(hi,0)
    for _ in range(55):
        mid=(lo+hi)/2
        if kernel(mid,0)<0:lo=mid
        else:hi=mid
    x=(lo+hi)/2
    w1,w2=kernel(x,1),kernel(x,2)
    fmax=c*sum(b**-2 for _,b in terms)
    lmax=2*c*sum(b**-3 for _,b in terms)
    third=24*c*sum(b**-4 for _,b in terms)
    m=cfg["meter_reduced_mass"];t=cfg["free_impulse_duration"]
    sigma=cfg["meter_gaussian_rms_x"];sp=1/(2*sigma)
    center=cfg["horizontal_coordinate_setting_error"]+fmax*t*t/(2*m)
    rms=sigma+center+sp*t/m
    mean_profile=abs(w2)*center+third*rms*rms/2
    # Global derivative bounds hold for all x; only centered moments use a sharp local W''.
    rms_force=w1+lmax*rms+sp/t
    each_failure=cfg["both_means_failure"]/2
    fiducial=cfg["independent_clamped_force_slope_error"]
    hw_sampling=(rms_force+fiducial)/math.sqrt(cfg["number_of_independent_preparations_each"]*each_failure)
    hw=mean_profile+fiducial+4*w1*cfg["input_double_probability_error"]+cfg["actual_mean_force_readout_bias"]+hw_sampling
    sources={}
    for name,key in [("gaussian","Gaussian_two_site_double_probability"),
                     ("correlated","non_Gaussian_same_cov_double_probability")]:
        prob=ref[key]
        parity=4*prob-1
        sources[name]=dict(double_probability=prob,parity_mean=parity,
                           nominal_force=-w1*parity,mean_force_interval=[-w1*parity-hw,-w1*parity+hw])
    fdelta=sources["correlated"]["nominal_force"]-sources["gaussian"]["nominal_force"]
    assert fdelta>2*hw and w1>1.9
    # Reverse the longitudinal offset of the electrode geometry. Potential and x traction are even.
    alt=c*(2/math.hypot(x,-z)-1/math.hypot(x,-z+d)-1/math.hypot(x,-z-d))
    assert abs(alt)<4e-13 and abs(kernel(x,0))<4e-13
    return dict(zero_spacing=x,slope_at_zero=w1,second_derivative_at_zero=w2,energy_at_zero=kernel(x,0),
                point_dipole_magic_spacing=math.sqrt(2)*z,
                exact_cross_energy_at_point_dipole_magic=kernel(math.sqrt(2)*z,0),
                single_physical_pair_unit_force_slope_offsets=[kernel(x+offs,1) for offs in [-.005,0.,.005]],
                global_force_and_next_derivative_bounds=[fmax,lmax,third],maximum_absolute_mean_shift=center,
                maximum_rms_relative_to_zero=rms,finite_pointer_profile_halfwidth=mean_profile,
                second_moment_root_force_estimate=rms_force,sampling_halfwidth_each=hw_sampling,
                total_halfwidth_each=hw,sources=sources,correlated_minus_gaussian_force=fdelta,
                difference_box=[fdelta-2*hw,fdelta+2*hw],zero_setting_parity_energy_splitting_at_most=
                2*(w1*cfg["horizontal_coordinate_setting_error"]+lmax*cfg["horizontal_coordinate_setting_error"]**2/2))


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b):check(x,y)
    else: assert math.isclose(a,b,rel_tol=2e-11,abs_tol=2e-13),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true");g.add_argument("--check",action="store_true")
    opts=ap.parse_args();out=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if opts.write: path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        check(out,json.loads(path.read_bytes()))
        subprocess.run([sys.executable,"-B",str(HERE/"entropy_from_force.py"),"--check"],check=True)
        print("2971 finite-charge null and force discrimination checked")
