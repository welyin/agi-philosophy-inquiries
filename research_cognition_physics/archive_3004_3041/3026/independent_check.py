"""Clamped Dirac sea probed by a calibrated twist; exact finite-time Bloch readout."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
L, M, LAMBDA = 12., 1., .5
SECTORS = tuple(range(-2,3))
TAU, WIDTH, STEP, RISE = 1., .08, .6, .001
READ_ERROR = .002


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def cross(a,b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def axis(k):
    e = math.hypot(k,M)
    return [k/e,0.,M/e], e


def rotate_mean(a,r,angle,smearing=0.):
    # Uniform average of precession centered on angle, halfwidth smearing.
    fixed = dot(a,r)
    sine, cosine = math.sin(angle),math.cos(angle)
    scale = math.sin(smearing)/smearing if smearing else 1.
    return [v*fixed + scale*((b-v*fixed)*cosine+c*sine)
            for v,b,c in zip(a,r,cross(a,r))]


def stationary(phi, n):
    k = (2*math.pi*n-phi)/L
    _,e = axis(k)
    current = M/(L*e)
    return {"n":n,"k":k,"transition_frequency":2*e,
            "current_weight":current*current,
            "minimal_force_weight":(L*k*current)**2,
            "rotated_kinetic_force_weight":(L*k*current)**2 + (LAMBDA*k)**2,
            "rotated_mass_force_weight":(L*k*current)**2 + (LAMBDA*M)**2}


def forward(phi, delta, delay):
    out = dict(minimal=0.,rotate_mass=0.,rotate_kinetic=0.,current=0.,work=0.)
    by_mode = []
    for n in SECTORS:
        k = (2*math.pi*n-phi)/L
        a,e = axis(k)
        b,ep = axis(k-delta/L)
        vac = [-x for x in a]
        middle = rotate_mean(b,vac,2*ep*TAU)
        final = rotate_mean(a,middle,2*e*delay,e*WIDTH)
        dx,dy,_ = [x-v for x,v in zip(final,vac)]
        p = (1+dot(a,middle))/2
        independent_p = (M*delta/L/e/ep*math.sin(ep*TAU))**2
        assert abs(p-independent_p) < 3e-15
        vals = {"minimal":k*dx,"rotate_mass":k*dx+LAMBDA*M*dy,
                "rotate_kinetic":k*(dx-LAMBDA*dy),
                "current":dx/L,"work":2*e*p}
        for name,v in vals.items():
            out[name] += v
        by_mode.append(vals["current"])
    weighted = L*sum((2*math.pi*n-phi)/L*i for n,i in zip(SECTORS,by_mode))
    assert abs(weighted-out["minimal"]) < 1e-12
    return out


def signed_error(phi, delay, model):
    # Independent instrument targets. Same bias/mass/length throughout the two
    # polarities. Initial current and force equilibrium offsets cancel.
    d_m,d_l,d_bias,d_amp = 1e-5,.0001,.0001,.0002
    d_tau,d_delay = .0001,.0001
    total = 0.
    for n in SECTORS:
        k = abs((2*math.pi*n-phi)/L)
        dk = (d_bias+k*d_l)/(L-d_l)
        dp = (d_amp+STEP/L*d_l)/(L-d_l)
        dfree = math.hypot(dk,d_m)
        dpulse = math.hypot(dk+dp,d_m)
        e = math.hypot(k,M)
        ep = math.hypot(k+STEP/L,M)
        # Trace-norm error of the prepared lower-band projector bounded by
        # the distance of the initial unit Bloch vectors, then two Duhamel bounds.
        density_err = 2*dfree/(M-d_m) + 2*(
            (TAU+d_tau)*dpulse + (ep+dpulse)*d_tau +
            (delay+WIDTH/2+d_delay)*dfree + (e+dfree)*d_delay +
            (STEP+d_amp)/(L-d_l)*RISE)
        if model == "rotate_mass":
            f,df = math.hypot(k,LAMBDA*M), math.hypot(dk,LAMBDA*d_m)
        elif model == "rotate_kinetic":
            factor = math.hypot(1,LAMBDA)
            f,df = factor*k, factor*dk
        else:
            f,df = k,dk
        total += f*density_err + df
    return 2*(total + READ_ERROR)


def calculate():
    spectra = {}
    runs = {}
    for bias,phi in [("zero",0.),("quarter_twist",math.pi/2)]:
        spectra[bias] = [stationary(phi,n) for n in SECTORS]
        for delay in [.5,1.]:
            plus,minus = forward(phi,STEP,delay),forward(phi,-STEP,delay)
            diff = {k:plus[k]-minus[k] for k in plus}
            bounds = {}
            for model in ["minimal","rotate_mass","rotate_kinetic"]:
                half = signed_error(phi,delay,model)
                bounds[model] = [diff[model]-half,diff[model]+half]
            runs[f"{bias}_{delay}"] = {
                "sign_difference":diff,"signed_force_observation_boxes":bounds,
                "pulse_work_plus_minus":[plus["work"],minus["work"]]}
    assert abs(runs["zero_0.5"]["sign_difference"]["minimal"]) < 1e-12
    intervals = runs["quarter_twist_0.5"]["signed_force_observation_boxes"]
    assert intervals["minimal"][1] < intervals["rotate_kinetic"][0]
    return {"status":"Model forecast; all gates, metrology and halfwidths conditional",
            "flat_twist_spectra":spectra,"after_pulse_observations":runs,
            "quarter_twist_primary_box_separation":
                intervals["rotate_kinetic"][0]-intervals["minimal"][1],
            "nominal_parameters":{"length":L,"mass":M,"twist_step":STEP,
                "duration":TAU,"acquisition_width":WIDTH,"max_linear_edge_duration":RISE,
                "additional_mean_force_error_per_setting":READ_ERROR}}


def rounded(obj):
    if isinstance(obj,float):
        return round(obj,12)
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = rounded(calculate())
    target = HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    elif json.loads(target.read_text(encoding="utf-8")) != result:
        raise SystemExit("Stored 3026 independent results differ")
    else:
        print("3026 independent fixed-ring flux/strain check OK")
