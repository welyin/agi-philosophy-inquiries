"""Generate resolved recoil lines from a dimer, solve two unknown charge contrasts, and hold out an unfit spectrum."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


def response(q, m, c, d, omega, nmax):
    total=sum(m)
    mu=math.prod(m)/total
    variance=1/(2*mu*omega)
    fractions=(m[1]/total,-m[0]/total)
    # Exact <n|exp(i q x_s)|0>, with recoil shared with the free center of mass.
    amplitudes=[w*cmath.exp(1j*q*f*d-.5*q*q*f*f*variance)
                for f,w in zip(fractions,c)]
    steps=[1j*q*f*math.sqrt(variance) for f in fractions]
    intensities=[]
    for n in range(nmax+1):
        intensities.append(abs(sum(amplitudes))**2)
        amplitudes=[x*z/math.sqrt(n+1) for x,z in zip(amplitudes,steps)]
    static=math.fsum(intensities)
    e_cm=q*q/(2*total)
    first=math.fsum(w*(e_cm+n*omega) for n,w in enumerate(intensities))
    cosine=math.cos(q*d)*math.exp(-q*q*variance/2)
    return {"mean":first/static,"elastic_fraction":intensities[0]/static,
            "one_quantum_fraction":intensities[1]/static,"internal_deposit":first/static-e_cm,
            "conditional_intensity":static, "first_unnormalized":first,"geometry":cosine}


def tail(q,m,c,omega,nmax):
    total=sum(m)
    var=total/(2*math.prod(m)*omega)
    zero,number=0.,0.
    for f,w in zip((m[1]/total,m[0]/total),c):
        lam=q*q*f*f*var
        assert lam<nmax+1
        # Positive series bound for exp(-lam)*sum_{n=k}^infty lam^n/n!
        def pois(k):
            return math.exp(-lam)*lam**k/math.factorial(k)/(1-lam/(k+1))
        zero+=2*w*w*pois(nmax+1)
        number+=2*w*w*lam*pois(nmax)
    return zero,zero*q*q/(2*total)+omega*number


def infer(qs,observed,m):
    first,second=observed
    a,b=(q*q/(2*obs["mean"]) for q,obs in zip(qs,observed))
    slope=(b-a)/(second["geometry"]-first["geometry"])
    intercept=a-slope*first["geometry"]
    x=(1-intercept/m[1])/(1/m[0]-1/m[1])
    y=intercept-x
    assert x>0 and y>0
    return math.copysign(math.sqrt(y/x),slope),intercept,slope,x,y


def run(p):
    m,c=p["masses"],p["charges_for_forward_generation"]
    d,omega=p["spacing"],p["omega"]
    qs=p["calibration_momenta"]
    def obs(q,charge,levels):
        return response(q,m,charge,d,omega,levels)
    first=[obs(q,c,p["nmax_reference"]) for q in qs]
    ratio,intercept,slope,x,y=infer(qs,first,m)
    assert abs(slope*slope-4*x*y)<1e-12 and abs(ratio-c[1]/c[0])<1e-12
    h=p["holdout_momentum"]
    pred=obs(h,[1,ratio],p["nmax_reference"])
    real=obs(h,c,p["nmax_reference"])
    from_moments=h*h/(2*(intercept+slope*real["geometry"]))
    assert abs(from_moments-real["mean"])<1e-12
    assert abs(pred["one_quantum_fraction"]-real["one_quantum_fraction"])<1e-12
    g=math.sin(p["conditional_cold_copy_swap_angle"])**2
    lookup=[]
    for q in [*qs,h]:
        fine=obs(q,c,p["nmax_reference"])
        short=obs(q,c,p["nmax_readout"])
        zbound,ebound=tail(q,m,c,omega,p["nmax_readout"])
        assert 0<=ebound and fine["conditional_intensity"]-short["conditional_intensity"]<=zbound+1e-14
        assert fine["first_unnormalized"]-short["first_unnormalized"]<=ebound+1e-14
        full_strength=sum(w*w for w in c)+2*c[0]*c[1]*fine["geometry"]
        fsum=q*q/2*sum(w*w/mass for w,mass in zip(c,m))
        assert abs(fsum-fine["first_unnormalized"])<1e-12 and abs(full_strength-fine["conditional_intensity"])<1e-12
        assert q*q/(2*sum(m))+p["nmax_readout"]*omega<p["minimum_kinematic_c_in_model_units"]*q
        gap=(ebound+short["mean"]*zbound)/short["conditional_intensity"]
        assert abs(short["mean"]-fine["mean"])<=gap+1e-14
        # Normalize both omitted moments without knowing charges or total fluence.
        pure_tails = [tail(q,m,charges,omega,p["nmax_readout"]) for charges in ([1,0],[0,1])]
        b0 = max(z for z,e in pure_tails)
        b1 = max(e for z,e in pure_tails)
        floor = 1-abs(fine["geometry"])-.01-b0
        assert floor > 0
        blind_gap = (b1+abs(short["mean"])*b0)/floor
        assert abs(short["mean"]-fine["mean"])<=blind_gap+1e-14
        lookup.append({"q":q,"distance_cosine":round(fine["geometry"],10),
                       "detected_mean_transfer":round(fine["mean"],10),
                       "charge_independent_tail_upper_with_geometry_uncertainty":float(f"{blind_gap:.8g}"),
                       "finite_energy_window_mean_error_upper":float(f"{gap:.8g}")})
    return {"momentum_scan":lookup,"squared_charge_over_mass_normalization":[round(x,9),round(y,9)],
            "relative_charge_from_blind_inference":round(ratio,9),
            "third_setting":{key:round(pred[key],9) for key in ("elastic_fraction","one_quantum_fraction","internal_deposit","mean")},
            "third_setting_cold_copy_energy_receipt":round(g*pred["internal_deposit"],9),
            "third_setting_charge_sign_reversed_mean":round(obs(h,[1,-ratio],p["nmax_reference"])["mean"],9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    folder=Path(__file__).resolve().parent
    result=run(json.loads((folder/"inputs.json").read_text(encoding="utf-8")))
    path=folder/"results.json"
    if checking:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
