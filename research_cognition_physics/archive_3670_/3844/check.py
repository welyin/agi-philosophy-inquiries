from pathlib import Path
import argparse
import json
import math
import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text(encoding="utf8"))


def extrema(mass_lo,mass_hi,weight,maximize,total):
    """Extremum over ring mass intervals and one exact total-mass constraint."""
    p = mass_lo.copy()
    budget = total-sum(p)
    assert budget >= -1e-11 and sum(mass_hi)>=total-1e-11
    order = np.argsort(-weight if maximize else weight)
    for j in order:
        delta = min(max(0,budget),mass_hi[j]-p[j])
        p[j] += delta
        budget -= delta
    assert abs(budget)<1e-10
    return p @ weight


def factor(x):
    return 3*(x*math.cosh(x)-math.sinh(x))/x**3


def projected(R,m,dm,nglobal,d,length):
    width = d["annular_width_um"]*1e-6
    err = d["center_offset_bound_um"]*1e-6
    env = R*d["radius_envelope_over_nominal"]
    nr = math.ceil((env+err)/width)
    edges = np.arange(nr+1)*width
    a,b = edges[:-1],edges[1:]
    area = math.pi*(b*b-a*a)
    density = m/(4*math.pi/3*R**3)
    cap = d["rho_upper_kg_m3"]
    assert density <= cap
    k = d["mass_attenuation_m2_kg"]
    klo = k*(1-d["coefficient_relative_bound"])
    khi = k*(1+d["coefficient_relative_bound"])
    tmin = math.exp(-2*khi*cap*env)
    n0 = d["open_photon_expectation_per_annulus"]
    failure = d["family_failure_probability"]
    sample_noise = math.sqrt(3*math.log(2*nglobal/failure) /
                             (n0*(1-d["flat_fraction"])*tmin))
    flat = d["flat_fraction"]
    bg = d["residual_background_each_pixel_over_open"]/tmin
    lo_ratio=(1-flat)*(1-sample_noise)-bg
    hi_ratio=(1+flat)*(1+sample_noise)+bg
    assert lo_ratio>0 and 0<sample_noise<1

    # Simulated, uniform object. Integrate exp(-k Sigma) in the ring using chord
    # half-length as variable; rays missing the sphere transmit without loss.
    xu,w = leggauss(36)
    h_left=np.sqrt(np.maximum(0,R*R-a*a))
    h_right=np.sqrt(np.maximum(0,R*R-b*b))
    h=(h_left+h_right)[:,None]/2+(h_left-h_right)[:,None]*xu/2
    integral=(np.exp(-2*k*density*h)*h) @ w * (h_left-h_right)
    outside=np.maximum(0,b*b-np.maximum(a*a,R*R))
    trans=(integral+outside)/(b*b-a*a)
    ta=-np.log(trans)
    radial_lo=np.minimum(env,np.maximum(0,a-err))
    radial_hi=np.minimum(env,b+err)
    oscillation=2*khi*cap*np.sqrt(radial_hi**2-radial_lo**2)
    mass_lo=np.maximum(0,ta+math.log(lo_ratio))*area/(m*khi)
    mass_hi=np.maximum(0,ta+math.log(hi_ratio)+oscillation**2/8)*area/(m*klo)
    mass_hi=np.minimum(mass_hi,area*2*cap*np.sqrt(np.maximum(0,env**2-radial_lo**2))/m)
    smallest=max(1-dm/m,sum(mass_lo))
    largest=min(1+dm/m,sum(mass_hi))
    assert smallest<=largest
    lower=extrema(mass_lo,mass_hi,np.i0(radial_lo/length),False,smallest)
    upper=extrema(mass_lo,mass_hi,np.i0(radial_hi/length),True,largest)
    nom=factor(R/length)
    assert lower<nom<upper
    return {"bins":nr,"true_form":nom,"lower_relative":lower/nom,"upper_relative":upper/nom,
            "min_transmission_receivable":tmin,"simulated_min_transmission":float(min(trans)),
            "sample_fraction_simultaneous_bound":sample_noise,
            "incident_J_at_nominal_flux":nr*n0*d["energy_keV"]*1e3*1.602176634e-19,
            "uncollided_beam_removed_J_at_nominal":sum(1-trans)*n0*d["energy_keV"]*1e3*1.602176634e-19}


def blind_difference(g,d,lam):
    """Axial Yukawa harmonic of a 3-ball perturbation along the imaging beam."""
    R=g["source_radius_m"]; rt=g["target_radius_m"]
    h=d["blind_ball_fraction_radius"]*R
    shift=d["blind_displacement_over_R"]*R
    ref=R+rt+g["example_surface_gap_m"]
    phase=np.arange(256)*2*math.pi/256
    z=ref+g["drive_peak_m"]*np.cos(phase)
    def response(source_radius,offset):
        r=z-offset
        s=r/lam
        # Units common to the two source assemblies; actual radii are moderate.
        return factor(source_radius/lam)*np.mean(np.sin(phase)**2*np.exp(-s)*(s*s+2*s+2)/r**3)
    mass_fraction=d["blind_density_fraction"]*(h/R)**3
    perturbation=.5*(response(h,shift)+response(h,-shift))-response(h,0)
    return 2*mass_fraction*perturbation/response(R,0)


def calculate(inp):
    g=read(ROOT/inp["gold"]); thermal=read(ROOT/inp["thermal"])
    prev = read(ROOT/inp["force"])
    d=inp["design"]
    R=g["source_radius_m"]; rt=g["target_radius_m"]
    nglobal=sum(math.ceil((r*d["radius_envelope_over_nominal"]+
                          d["center_offset_bound_um"]*1e-6)/(d["annular_width_um"]*1e-6))
                for r in (R,rt))
    ans={}
    for lu in inp["lengths_um"]:
        length=lu*1e-6
        src=projected(R,g["source_mass_kg"],d["source_mass_error_kg"],nglobal,d,length)
        tgt=projected(rt,g["target_mass_kg"],d["target_mass_error_kg"],nglobal,d,length)
        row=next(x for x in prev["rows"] if x["lambda_um"]==lu)
        nominal=row["nominal_axial_extra_aN_at_stanford_limit"]
        band=[src[k]*tgt[k]*nominal for k in ("lower_relative","upper_relative")]
        def axial_shape(offset):
            theta = np.arange(256)*2*math.pi/256
            r = R+rt+g["example_surface_gap_m"]+offset+g["drive_peak_m"]*np.cos(theta)
            x = r/length
            return np.mean(np.sin(theta)**2*np.exp(-x)*(x*x+2*x+2)/r**3)
        dz=d["conditional_vertical_spacing_error_m"]
        spacing_band=[v*axial_shape(displacement)/axial_shape(0) for v,displacement in zip(band,(dz,-dz))]
        result={"source":src,"target":tgt,"unit_projection_force_ratio_bounds":[v/nominal for v in band],
                "with_conditional_spacing_error_aN":spacing_band,
                "stanford_cap_positive_alpha_force_aN":band,
                "opposite_profiles_same_projection_fractional_force_difference":blind_difference(g,d,length)}
        if lu==66:
            result["unit_alpha_upper_aN"]=max(spacing_band)/150
            result["thermal_sigma_over_unit_alpha_upper"]=thermal["one_signed_window_thermal_sigma_aN"]/result["unit_alpha_upper_aN"]
        ans[str(lu)]=result
    return ans


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):
        return [stable(v) for v in x]
    return float(f"{x:.9g}") if isinstance(x,float) else x


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    r=stable(calculate(read(ROOT/"inputs.json")))
    dest=ROOT/"results.json"
    if args.check:
        assert read(dest)==r
        print("3844 projected form factor, optical errors and line-of-sight ambiguity verified")
    else:
        dest.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
