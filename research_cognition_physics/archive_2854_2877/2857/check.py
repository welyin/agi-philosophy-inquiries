"""Match one finite Higgs fluctuation band across curvature and the replica cut."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8-sig"))

def positive_pair_sum(edges, circumference, cutoff):
    # Exclude the zero image, so tiny finite-size terms survive summation.
    result = np.zeros_like(edges)
    for n in range(1,cutoff+1):
        result += 2*np.exp(-(n*circumference)**2/(4*edges))
    return result

def image_tail(length, maximum_u, cutoff):
    c=length**2/(4*maximum_u)
    return 2*math.exp(-c*(cutoff+1)**2)/(-math.expm1(-c*(2*cutoff+3)))

def integrals(rect, limits, cells, cutoff):
    lx,ly=rect
    lower,upper=limits
    edges=np.geomspace(lower,upper,cells+1)
    # In the integration variable t=log u, the factor e^-u/u decreases.
    weights=np.exp(-edges)/edges
    dt=np.diff(np.log(edges))
    x=positive_pair_sum(edges,lx,cutoff)
    y=positive_pair_sum(edges,ly,cutoff)
    images=x+y+x*y
    tx,ty=image_tail(lx,upper,cutoff),image_tail(ly,upper,cutoff)
    missed=tx*(1+y[-1])+ty*(1+x[-1])+tx*ty
    area_factor=lx*ly/(48*math.pi)
    # Area density and image factor are separately monotone; use opposite ends.
    def estimate(values,remainder):
        mid=float(np.sum(dt*(weights[:-1]*values[:-1]+weights[1:]*values[1:])/2))
        lo=float(np.sum(dt*weights[1:]*values[:-1]))
        hi=float(np.sum(dt*weights[:-1]*(values[1:]+remainder)))
        guard=1e-13*max(1,hi)
        return {"estimate":mid*area_factor,"bounds":[max(0,lo-guard)*area_factor,(hi+guard)*area_factor]}
    return {"local":estimate(np.ones_like(edges),0.0),"images":estimate(images,missed)}

def complement_bound(rect,limits):
    # Only the nonzero images are UV finite. Keep the local term in its finite band.
    lx,ly=rect
    u0,u1=limits
    a=min(lx,ly)**2/4
    q=math.exp(-a/u0)
    uv=4*q/(a*(1-q)**2)
    c=2*math.sqrt(math.pi)*(1/lx+1/ly)
    d=4*math.pi/(lx*ly)
    ir=math.exp(-u1)*(c/u1**1.5+d/u1)
    return lx*ly*(uv+ir)/(48*math.pi)

def calculate():
    cfg=read("inputs.json")
    mass=read(cfg["higgs"])["higgs_mass_GeV"]
    vev=read(cfg["higgs_matching"])["vev_from_same_weak_scale_GeV"]
    planck=read(cfg["newton"])["planck_energy_GeV"]
    heavy=read(cfg["heavy_threshold"])["electron_box_alternative"]["Mc_GeV"]
    rects=cfg["rectangles_in_inverse_higgs_mass"]
    assert math.prod(rects["square"])==math.prod(rects["narrow"])
    band=cfg["proper_time_band_in_inverse_mass_squared"]
    long_band=cfg["additional_finite_band"]
    args=cfg["integration_cells"],cfg["max_positive_winding"]
    holdouts={}
    for name,rect in rects.items():
        fixed=integrals(rect,band,*args)
        small=integrals(rect,[band[0],1.0],*args)
        large=integrals(rect,[1.0,band[1]],*args)
        for key in ("images","local"):
            lo=small[key]["bounds"][0]+large[key]["bounds"][0]
            hi=small[key]["bounds"][1]+large[key]["bounds"][1]
            assert lo<=fixed[key]["estimate"]<=hi
        extended=integrals(rect,long_band,*args)["images"]
        holdouts[name]={"finite_band":fixed,"longer_finite_band_images":extended,
                        "infinite_gaussian_extension_image_tail_bound":complement_bound(rect,long_band)}
    def difference(block):
        if block=="finite_band":
            large=holdouts["narrow"][block]["images"];small=holdouts["square"][block]["images"]
        else:
            large=holdouts["narrow"][block];small=holdouts["square"][block]
        return [large["bounds"][0]-small["bounds"][1],large["bounds"][1]-small["bounds"][0]]
    diff=difference("finite_band")
    ext=difference("longer_finite_band_images")
    assert .940<diff[0]<diff[1]<.943 and .994<ext[0]<ext[1]<.997
    area=math.prod(rects["square"])/mass**2
    I=holdouts["square"]["finite_band"]["local"]["estimate"]*48*math.pi/area
    flat={}
    for xi in cfg["xi_settings"]:
        kinetic=(1-6*xi)*I/(12*math.pi)
        ent=I/(48*math.pi);wald=-xi*I/(8*math.pi)
        assert math.isclose(kinetic/4,ent+wald,abs_tol=1e-12)
        flat[str(xi)]={"delta_inverse_G_GeV2":kinetic,"fraction_of_calibrated_inverse_G":kinetic/planck**2,
                        "statistical_area_density_GeV2":ent,"surface_contact_density_GeV2":wald}
    hi,lo=mass/math.sqrt(band[0]),mass/math.sqrt(band[1])
    # Six real degrees for the heavy complex colour triplet, minimal coupling.
    log_bound=math.log10(6*(hi**2-lo**2)/(12*math.pi))-(heavy/hi)**2/math.log(10)
    return {"m_h_GeV":mass,"v_GeV":vev,"matched_heavy_mass_GeV":heavy,"band_scales_GeV":[lo,hi],
            "area_GeV_minus2":area,"flat_band_mass_integral_GeV2":I,"flat_responses":flat,
            "heavy_log10_upper_on_delta_inverse_G_in_GeV2":log_bound,"surfaces":holdouts,
            "same_area_statistical_difference_interval":diff,"longer_finite_band_same_area_interval":ext,
            "same_area_conical_difference_at_conformal_coupling":0.0}

def agree(left,right):
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(agree(v,right[k]) for k,v in left.items())
    if isinstance(left,list):
        return len(left)==len(right) and all(agree(x,y) for x,y in zip(left,right))
    return math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-22)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert agree(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(result["same_area_statistical_difference_interval"])
