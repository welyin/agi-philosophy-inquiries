import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def simpson_run(field,h):
    """All cumulative integrals from the quadratic through consecutive triples."""
    a,b,c=field[:-2:2],field[1::2],field[2::2]
    result=np.zeros(len(field))
    result[2::2]=np.cumsum(h*(a+4*b+c)/3)
    result[1::2]=result[:-2:2]+h*(5*a+8*b-c)/12
    return result


def derivative(field,h,even=False):
    out=np.gradient(field,h,edge_order=2)
    out[2:-2]=(field[:-4]-8*field[1:-3]+8*field[3:-1]-field[4:])/(12*h)
    if even:
        out[0]=0.
    return out


def matter(sol):
    ri,u,v,omega=sol
    h=ri[0]
    r=np.r_[0.,ri,ri[-1]+h]
    def field(q):
        samples=q/ri
        return np.r_[(15*samples[0]-6*samples[1]+samples[2])/10,samples,0.]
    f,sg=field(u),field(v)
    fp,sp=derivative(f,h,True),derivative(sg,h,True)
    time=omega**2*f*f
    grad=fp**2+sp**2/2
    potential=f*f*(1-sg)**2+sg*sg/2
    density=grad+time+potential
    dmin=4*potential+2*grad-2*time
    dc=2*f*f*(1-sg)+sg*sg
    size=2*f*f+sg*sg
    Imin=simpson_run(r*r*dmin,h)
    boundary=r*r*derivative(size,h,True)/2
    Ic=Imin-boundary
    I_direct=simpson_run(r*r*dc,h)
    E=simpson_run(r*r*density,h)[-1]
    return r,dmin,dc,Imin,Ic,I_direct,E


def pair(profiles,bare_scale,rc):
    cal=profiles[0]
    i=round(rc/cal[0][1])
    b=10*rc**3/cal[4][i]   # y=2 gives y+2y²=10 at the calibration radius.
    out=[]
    for r,dmin,dc,Imin,Ic,Id,E in profiles:
        h=r[1]
        scan=Ic[1:]/r[1:]**3
        # At the first two samples only, numerical integration of the derivative
        # term is ill-conditioned. Use the independent analytic trace there.
        scan[:2]=Id[1:3]/r[1:3]**3
        source=np.r_[dc[0]/3,scan]
        y=(np.sqrt(1+8*b*source)-1)/4
        z=derivative(r*y,h)
        kt=1+2*(z+2*y)
        kr=1+4*y
        ka=1+2*(z+y)
        assert min(kt.min(),kr.min(),ka.min())>0.
        kwkb=max(1/rc,*(abs(derivative(np.log(k),h)[i]) for k in (kt,kr,ka)))
        nonzero=dmin<0.
        alpha_positive=np.max(-dmin[nonzero]/(dc[nonzero]-dmin[nonzero]))
        alpha_center=(-1/(3*b)-dmin[0])/(dc[0]-dmin[0])
        near=slice(i,round(18/h)+1)
        travel=simpson_run(np.sqrt(kt[near]/kr[near]),h)[-1]
        out.append({"d_min_at_0":dmin[0],"d_conf_at_0":dc[0],
                    "y_r12":y[i],"force_fraction_r12":1/(1+2*y[i]),
                    "radial_c2":kr[i]/kt[i],"angular_c2":ka[i]/kt[i],
                    "c_angular_over_c_radial":math.sqrt(ka[i]/kr[i]),
                    "local_K_time_radial_angular":[kt[i],kr[i],ka[i]],
                    "integrated_conf_via_boundary_over_energy":Ic[-1]/E,"direct_conf_over_energy":Id[-1]/E,
                    "max_cumulative_mismatch_over_energy":float(np.max(abs(Ic-Id))/E),
                    "minimal_central_discriminant":1+8*b*dmin[0]/3,
                    "alpha_center_time_necessary":alpha_center,"alpha_nonnegative_grid_sufficient":alpha_positive,
                    "background_inverse_scale_at_12":kwkb,"bare_cutoff_over_background_scale":bare_scale/kwkb,
                    "formal_radial_time_12_to_18":travel})
    return {"h":cal[0][1],"b":b,"samples":out,"absolute_radial_force_ratio":
            out[1]["y_r12"]/out[0]["y_r12"]}


def compute():
    spec=importlib.util.spec_from_file_location("radial_matter",HERE.parent/"3308"/"check.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    params=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE.parent/"3316"/"window_results.json").read_bytes())
    wc=json.loads((HERE.parent/"3316"/"window_inputs.json").read_bytes())
    mstar=math.sqrt(old["T"]*params["induced_Mpl_species"]/(6*params["beta_squared"]))
    states=[None,None]
    rows=[]
    for n in (640,1280):
        states=[mod.solve(q,32.,n,s) for q,s in zip((2000.,4000.),states)]
        p=[matter(s) for s in states]
        b=10*12**3/p[0][4][round(12/p[0][0][1])]
        bare=(wc["lambda_squared"]*b*mstar)**(-1/3)
        rows.append(pair(p,bare,12.))
    for row in rows[-1]["samples"]:
        assert abs(row["direct_conf_over_energy"]-1)<2e-5
        assert row["max_cumulative_mismatch_over_energy"]<2e-5
    assert abs(rows[0]["samples"][1]["radial_c2"]-rows[1]["samples"][1]["radial_c2"])<1e-4
    return {"profiles_in_r0_mass_units":rows,"bare_Lambda_over_m":bare}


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
        assert math.isclose(a,b,rel_tol=5e-7,abs_tol=1e-9),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    res=compute()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(res,json.loads(path.read_bytes()))
        print("3319 boundary flux and characteristic comparison OK")
    else:
        path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
