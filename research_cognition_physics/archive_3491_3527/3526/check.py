"""Independent infrared parameters predict rotational distortion in measured CO lines."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
MHZ = 29979.2458


def rotation_curvature(js):
    j, k = js
    return np.array([1/j,-1/k])/(4*(k*k-j*j))


def sextic_curvature(js):
    j,k,l=js
    return (np.array([0.,-1/k,1/l])/(l*l-k*k) -
            np.array([-1/j,1/k,0.])/(k*k-j*j))/(6*(l*l-j*j))


def radial(grid, limits, be, omega, anh, levels, alpha=None):
    i = np.arange(1,grid+1)
    lo,hi=limits
    r=lo+(hi-lo)*i/(grid+1)
    sin=np.sqrt(2/(grid+1))*np.sin(np.pi*np.outer(i,i)/(grid+1))
    kin=(sin*(be*(np.pi*i/(hi-lo))**2))@sin.T
    depth=omega**2/(4*anh)
    width=math.sqrt(anh/be)
    b=be/r**2
    y=-np.expm1(-width*(r-1))
    c3,c4=0.,0.
    if alpha is not None:
        a1=-1-alpha*omega/(6*be**2)
        a2=1.25*a1*a1-2*anh/(3*be)
        c3=1+a1/width
        c4=a2/width**2-7/12+1.5*c3
        assert c4>0 and c3*c3<4*c4
    h0=kin+np.diag(depth*y**2*(1+c3*y+c4*y**2))
    e,v=np.linalg.eigh(h0)
    source=v.T@(b*v[:,0])
    pieces=source[1:]**2/(e[1:]-e[0])
    # Rayleigh-Schrödinger: +H X^3. Reduced resolvents have two negative signs.
    response=v[:,1:]@(source[1:]/(e[1:]-e[0]))
    sextic=float(response @ ((b-source[0])*response))
    terms={}
    for j in sorted(set(levels)):
        terms[j]=np.linalg.eigvalsh(h0+np.diag(j*(j+1)*b))[0] if j else e[0]
    line={j:(terms[j]-terms[j-1])*MHZ for j in levels if j-1 in terms and j>0}
    return dict(shape_y_cubic=c3,shape_y_quartic=c4,B0_cm=float(source[0]), D0_MHz=float(sum(pieces))*MHZ,
                H0_MHz=sextic*MHZ, D0_first_excited_fraction=float(pieces[0]/sum(pieces)),
                D0_first_two_fraction=float(sum(pieces[:2])/sum(pieces)),
                calculated_v1_minus_v0_cm=e[1]-e[0],line_MHz=line)


def calculate(p):
    ir=p["infrared"]
    be=(3*ir["B0"][0]-ir["B1"][0])/2
    be_err=(3*ir["B0"][1]+ir["B1"][1])/2
    omega, dw=ir["omega_e"]
    anh, da=ir["omega_ex_e"]
    measured=p["microwave_and_far_ir"]
    obs={j:c+r for j,c,r,_,_ in measured["rows"]}
    sigma={j:s for j,_,_,s,_ in measured["rows"]}
    rounding=measured["printed_calculated_plus_residual_rounding_bound_MHz"]
    levels={j-i for j in obs for i in (0,1)} | {0}
    specs=p["radial_model"]
    def run_model(n,bb=be,ww=omega,aa=anh):
        return radial(n,specs["dimensionless_radius_interval"],bb,ww,aa,levels)
    runs=[run_model(n) for n in specs["sine_grids"]]
    ref=runs[-1]
    alpha=ir["B0"][0]-ir["B1"][0]
    def run_shape(n,bb=be,ww=omega,aa=anh,al=alpha):
        return radial(n,specs["dimensionless_radius_interval"],bb,ww,aa,levels,al)
    shaped=run_shape(specs["sine_grids"][-1])
    shaped_previous=run_shape(specs["sine_grids"][1])
    larger=radial(specs["sine_grids"][-1],specs["larger_radius_interval"],be,omega,anh,levels,alpha)
    shape_corners=[]
    for s,t,u,h in itertools.product((-1,1),repeat=4):
        b0=ir["B0"][0]+s*ir["B0"][1]
        b1=ir["B1"][0]+t*ir["B1"][1]
        shape_corners.append(run_shape(specs["sine_grids"][1],(3*b0-b1)/2,omega+u*dw,anh+h*da,b0-b1))
    # Stress-test shared calibration errors at all 8 corners; not a likelihood.
    corners=[run_model(specs["sine_grids"][1],be+s*be_err,omega+t*dw,anh+u*da)
             for s,t,u in itertools.product((-1,1),repeat=3)]
    kratzer=lambda bb,ww:4*bb**3/ww**2*MHZ
    dk=kratzer(be,omega)
    dk_bounds=[kratzer(be-be_err,omega+dw),kratzer(be+be_err,omega-dw)]
    rows=[]
    for js in [*measured["distortion_contrasts"],measured["sextic_contrast"]]:
        w=rotation_curvature(js) if len(js)==2 else sextic_curvature(js)
        def combine(mapping):
            return float(w@np.array([mapping[j] for j in js]))
        observed=combine(obs)
        width=float(abs(w)@np.array([sigma[j] for j in js]))
        tab_width=rounding*sum(abs(w))
        pred=combine(ref["line_MHz"])
        variations=[combine(c["line_MHz"]) for c in corners]
        shaped_pred=combine(shaped["line_MHz"])
        shape_variations=[combine(c["line_MHz"]) for c in shape_corners]
        rows.append(dict(upper_J=js,contrast_weights=w.tolist(),observed_MHz=observed,
                         one_sigma_upper_bound_MHz=width,print_rounding_bound_MHz=tab_width,
                         kratzer_MHz=dk if len(js)==2 else 0.,
                         morse_full_MHz=pred,relative_model_minus_observed=pred/observed-1,
                         morse_at_eight_IR_corners_MHz=[min(variations),max(variations)],
                         grid_change_MHz=pred-combine(runs[-2]["line_MHz"]),
                         shape_from_IR_alpha_MHz=shaped_pred,
                         shape_relative_model_minus_observed=shaped_pred/observed-1,
                         shape_at_16_IR_corners_MHz=[min(shape_variations),max(shape_variations)],
                         shape_grid_change_MHz=shaped_pred-combine(shaped_previous["line_MHz"]),
                         shape_box_change_MHz=shaped_pred-combine(larger["line_MHz"])))
    assert abs(ref["calculated_v1_minus_v0_cm"]-(omega-2*anh)) < 1e-7
    assert max(abs(ref["line_MHz"][j]-runs[-2]["line_MHz"][j]) for j in obs)<.0002
    assert abs(ref["D0_MHz"]-runs[-2]["D0_MHz"])<1e-9
    assert max(abs(shaped["line_MHz"][j]-larger["line_MHz"][j]) for j in obs)<.0002
    return dict(extracted_Be_cm=be,Be_width_from_two_reported_IR_widths=be_err,
                omega_e_cm=omega,morse_depth_cm=omega**2/(4*anh),morse_range_in_re_units=math.sqrt(anh/be),
                kratzer_equilibrium_D_MHz=dk,kratzer_one_input_width_box_MHz=dk_bounds,
                published_observed_frequency_MHz=obs,full_radial=ref,IR_shape_variant=shaped,
                grid_convergence=[dict(grid=n,D0_MHz=d["D0_MHz"],H0_MHz=d["H0_MHz"])
                                  for n,d in zip(specs["sine_grids"],runs)],held_out_contrasts=rows)


def simple(v):
    if isinstance(v,dict):
        return {str(k):simple(x) for k,x in v.items()}
    if isinstance(v,list):
        return [simple(x) for x in v]
    if isinstance(v,float):
        return float(f"{v:.13g}")
    return v


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=3e-11)
    return a==b


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    args=arg.parse_args()
    result=simple(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    path=HERE/"results.json"
    if args.check:
        assert equal(result,json.loads(path.read_text(encoding="utf-8")))
        print("3526 observed CO rotational contrasts and infrared-only radial model verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
