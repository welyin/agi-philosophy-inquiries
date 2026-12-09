"""Light and geometry readouts for the Chicago Cs condensate; no network required."""
from pathlib import Path
import argparse
import itertools
import json
import math

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
H = 6.62607015e-34
HBAR = H / (2 * math.pi)
C = 299792458.0
EPS = 8.8541878128e-12
BOHR_MAGNETON = 9.2740100783e-24
BOLTZMANN = 1.380649e-23


def light(wavelength_nm, wrong_helicity):
    """Conservative energy U=-response, and inclusive scattering."""
    omega = 2 * math.pi * C / (wavelength_nm * 1e-9)
    intensity = DATA["optical_power_density_W_cm2"] * 1e4
    helicity_responses = [0., 0.]
    rate = 0.
    for line in DATA["lines"]:
        atom_omega = 2 * math.pi * line["THz"] * 1e12
        delta, counter = atom_omega-omega, atom_omega+omega
        strength = (line["d_1e29_C_m"]*1e-29)**2 * intensity / (2*EPS*C*HBAR)
        cp, cm = line["plus"], line["minus"]
        helicity_responses[0] += strength * (cp/delta+cm/counter)
        helicity_responses[1] += strength * (cm/delta+cp/counter)
        weighted = (1-wrong_helicity)*cp + wrong_helicity*cm
        linewidth = 2 * math.pi * line["width_over_2pi_MHz"] * 1e6
        rate += strength / HBAR * linewidth * weighted / delta**2
    plus, minus = helicity_responses
    response = (1-wrong_helicity)*plus + wrong_helicity*minus
    # Ground-state Zeeman energy slope approx. -3 mu_B / 4.
    zeeman_mG = (plus-minus)*(1-2*wrong_helicity)/(1.5*BOHR_MAGNETON)*1e7
    return response, zeeman_mG, rate


def optical_zero(impurity):
    lo, hi = 866., 873.
    assert light(lo,impurity)[0]*light(hi,impurity)[0] < 0
    for _ in range(65):
        mid = (lo+hi)/2
        if light(mid,impurity)[0]*light(lo,impurity)[0] <= 0:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def length(field, intensity, gain_mG, b0, width):
    effective = field + (gain_mG/1000)*intensity/DATA["optical_power_density_W_cm2"]
    return DATA["resonance"]["abg_a0"] * (1-width/(effective-b0))


def settings(field, shift, b0, width):
    q = DATA["quench"]
    edge = length(field,0,shift,b0,width)
    center = length(field,q["peak_intensity_W_cm2"],shift,b0,width)
    # In all registered cases the effective field stays above the pole.
    den = field-b0-width
    peak_shift = -shift/1000*q["peak_intensity_W_cm2"]/DATA["optical_power_density_W_cm2"]
    assert field-b0-peak_shift>0
    if den <= 0:
        radius = None  # all finite radii attractive, including arbitrarily far out
    elif den >= peak_shift:
        radius = 0.
    else:
        radius = q["waist_um"] * math.sqrt(math.log(peak_shift/den)/2)
    return dict(center_a0=center,far_a0=edge,negative_radius_um=radius)


def calc():
    fit=DATA["resonance"]
    b0, db=fit["B0_G"]
    width, dw=fit["Delta_G"]
    shift, ds=fit["shift_mG_at_full_intensity"]
    optical=[]
    for phi in DATA["opposite_helicity_fraction_checks"]:
        zero=optical_zero(phi)
        _, beta, rate = light(DATA["near_null_measured_nm"],phi)
        optical.append(dict(opposite_fraction=phi,zero_nm=zero,model_mG=beta,
                            scattering_s_inv=rate,measured_L1_over_scattering=DATA["loss"]["measured_L1_s_inv"][0]/rate))
    uniform=DATA["uniform"]
    q=DATA["quench"]
    paths={}
    for label,gain in [("spectral_pure",optical[0]["model_mG"]),("spectral_995",optical[1]["model_mG"]),("expansion_gain",shift),("no_molecular_detuning",0.)]:
        predictions=[length(uniform["external_G"],i,gain,b0,width) for i in uniform["intensities"]]
        paths[label]=dict(in_situ_a0=predictions,
                          in_situ_resid_observed_minus_predicted_a0=[y-p for y,p in zip(uniform["heldout_in_situ_a0"],predictions)],
                          localized=[settings(field,gain,b0,width) for field in q["field_G"]])
    def intervals(mult):
        triples=list(itertools.product([b0-mult*db,b0+mult*db],[width-mult*dw,width+mult*dw],[shift-mult*ds,shift+mult*ds]))
        loc=[]
        for field in q["field_G"]:
            values=[settings(field,g,x,w) for x,w,g in triples]
            center=[k["center_a0"] for k in values]
            edge=[k["far_a0"] for k in values]
            radius=[k["negative_radius_um"] for k in values]
            loc.append(dict(center_range_a0=[min(center),max(center)],far_range_a0=[min(edge),max(edge)],
                            min_radius_um=min(x for x in radius if x is not None),
                            max_radius_um=None if None in radius else max(radius)))
        uniform_ranges=[]
        for intensity in uniform["intensities"]:
            values=[length(uniform["external_G"],intensity,g,x,w) for x,w,g in triples]
            uniform_ranges.append([min(values),max(values)])
        return dict(localized=loc,uniform_a0=uniform_ranges)
    # Post-hoc consistency witness only. This deliberately releases the fixed background.
    free_bg, intercept, slope, delta = 810., 1.32144, -.2384, .1565
    varying_bg = [free_bg*(1-1/(intercept+slope*i/225.)) for i in uniform["intensities"]]
    assert all(abs(pred-obs)<=width_obs for pred,obs,width_obs in zip(
        varying_bg, uniform["heldout_in_situ_a0"], uniform["quoted_width_a0"]))
    witness = dict(bg_a0=free_bg, b0_G=uniform["external_G"]-intercept*delta,
                   width_G=delta, field_shift_mG=1000*slope*delta, values_a0=varying_bg)
    assert abs(witness["b0_G"]-b0)<=db and abs(delta-width)<=dw
    assert abs(witness["field_shift_mG"]-shift)<=ds
    return dict(optical=optical,transfer=paths,box1=intervals(1),box2=intervals(2),
                posthoc_freed_background_witness=witness)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    target=HERE/"results.json"
    out=calc()
    if args.check:
        ref=json.loads(target.read_text(encoding="utf8"))
        def verify(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a: verify(a[key],b[key])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for aa,bb in zip(a,b): verify(aa,bb)
            elif a is None: assert b is None
            else: assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-10),(a,b)
        verify(out,ref)
        print("3715 optical transfer, in-situ holdout and local attraction checked")
    else:
        target.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
