"""Interobserver calorimetry at a nonzero two-species momentum exchange."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def energy(mass, b, p):
    return math.sqrt(mass*mass+b*p*p)


def observed_energy(mass, b, p, observer):
    v = b*p/energy(mass,b,p)
    vp = (v-observer)/(1-v*observer)
    return mass/math.sqrt(1-vp*vp/b)


def residual(m1, b1, m2, b2, p, u):
    first = observed_energy(m1,b1,-p,u)-observed_energy(m1,b1,p,u)
    second = observed_energy(m2,b2,p,u)-observed_energy(m2,b2,-p,u)
    return first+second


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def mv(matrix,vec):
    return [dot(row,vec) for row in matrix]


def inverse(matrix):
    a = [list(row)+[float(i==j) for j in range(3)] for i,row in enumerate(matrix)]
    for j in range(3):
        scale = a[j][j]
        assert abs(scale)>1e-10
        a[j]=[x/scale for x in a[j]]
        for i in range(3):
            if i!=j:
                coeff=a[i][j]
                a[i]=[x-coeff*y for x,y in zip(a[i],a[j])]
    return [row[3:] for row in a]


def oriented(mass, matrix, vec, axis, u):
    bvec=mv(matrix,vec)
    en=math.sqrt(mass**2+dot(vec,bvec))
    v=[x/en for x in bvec]
    part=dot(v,axis)
    shifted=[((part-u)*n+math.sqrt(1-u*u)*(x-part*n))/(1-u*part) for x,n in zip(v,axis)]
    return mass/math.sqrt(1-dot(shifted,mv(inverse(matrix),shifted)))


def bisect_up(func, lo, hi):
    assert func(lo)<0 and func(hi)>0
    for _ in range(70):
        mid=(lo+hi)/2
        if func(mid)<0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def holdout(q,p,ma,mb,ba,bb):
    return energy(ma,ba,p-q)+energy(mb,bb,q)-energy(ma,ba,p)-mb


def run():
    config=read("inputs.json")
    old=read(config["reference_carrying_heat_and_colour"])
    ba,ma=old["training_boxes_squared_speed_and_rest_energy"]
    mb=config["second_rest_energy_interval"]
    coarse=config["second_speed_squared_coarse_interval"]
    p=config["head_on_momentum"]
    ep=config["incoming_and_reversed_momentum_error"]
    pmin,pmax=p-ep,p+ep
    h=config["moving_calorimeter_speeds"][2]
    eta=config["absolute_error_on_each_energy_balance"]
    radius,magnitude=config["analytic_radius_and_modulus_bound"]
    # Uniform analytic continuation of each of the four massive positive branches.
    masses=(min(ma[0],mb[0]),max(ma[1],mb[1]))
    dlo=masses[0]**2/(masses[0]**2+coarse[1]*pmax**2)
    vmax=coarse[1]*pmax/energy(masses[0],coarse[1],pmax)
    analytic_lower=dlo-2*vmax*radius*max(abs(1-1/b) for b in coarse)-radius**2*(vmax**2+1/coarse[0])
    assert analytic_lower>0 and 4*masses[1]*(1+radius*vmax)/math.sqrt(analytic_lower)<magnitude
    q=h/radius
    trunc=magnitude/(3*radius)*q**4*(16/(1-4*q*q)-4/(1-q*q))
    obs=1.5*eta/h
    slope=trunc+obs
    coef_a=max(b*abs(1-b) for b in ba)/ma[0]**2
    eps=mb[1]**2*(coef_a+slope/(2*pmin**3))
    # The lower false branch near zero has already been independently excluded by coarse.
    assert coarse[0]>.5 and eps<.25
    bband=[(1+math.sqrt(1-4*eps))/2,(1+math.sqrt(1+4*eps))/2]
    sample={}
    for b in (1.,config["competing_lab_second_speed_squared"]):
        values=[residual(3,1,1,b,p,u) for u in config["moving_calorimeter_speeds"]]
        estimate=(8*(values[2]-values[1])-(values[3]-values[0]))/(12*h)
        derivative=-2*b*(1-b)*p**3
        assert abs(estimate-derivative)<=trunc+1e-10
        sample[str(b)]={"four_moving_energy_balances":values,"finite_difference":estimate,
                        "exact_derivative":derivative,"lab_energy_balance":residual(3,1,1,b,p,0)}
    P=config["asymmetric_holdout_reference_incoming_momentum"]
    # Positive outgoing p lies between 0 and P in this numerical contract. Simple
    # interval bounds suffice; strictly convex F has at most one nontrivial zero.
    def envelope(q,upper):
        if upper:
            return energy(ma[1],ba[1],P+ep-q)+energy(mb[1],bband[1],q)-energy(ma[0],ba[0],P-ep)-mb[0]
        return energy(ma[0],ba[0],P-ep-q)+energy(mb[0],bband[0],q)-energy(ma[1],ba[1],P+ep)-mb[1]
    roots=[bisect_up(lambda q:envelope(q,upper),1.3,3.2) for upper in (True,False)]
    qstar=bisect_up(lambda q:holdout(q,P,3,1,1,1),1.3,3.2)
    qcomp=bisect_up(lambda q:holdout(q,P,3,1,1,0.8),1.3,3.9)
    assert roots[0]<qstar<roots[1]<qcomp
    lo=energy(mb[1],bband[0],roots[0])-mb[1]
    hi=energy(mb[0],bband[1],roots[1])-mb[0]
    ident=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
    matrix=config["anisotropic_second_matrix"]
    vec=[1.,0.,0.]
    minus=[-x for x in vec]
    bvec=mv(matrix,vec)
    tensor=-2*dot(vec,bvec)
    grad=[tensor*(x-y) for x,y in zip(vec,bvec)]
    found=[]
    for direction in ident:
        def res(u):
            return (oriented(3,ident,minus,direction,u)-oriented(3,ident,vec,direction,u)
                    +oriented(1,matrix,vec,direction,u)-oriented(1,matrix,minus,direction,u))
        step=1e-5
        found.append((res(step)-res(-step))/(2*step))
    assert max(abs(x-y) for x,y in zip(grad,found))<1e-8
    # In an open interval the balance determines the slope of log(w), w=v/sqrt(1-v^2).
    # These are bounds conditional on a uniform 1% residual over the interval, not on four samples.
    target=2.4
    y_bounds=[target**(1/(1+g)) for g in (.01,-.01)]
    velocity_bounds=[y/math.sqrt(1+y*y) for y in y_bounds]
    assert velocity_bounds[0] < target/math.sqrt(1+target**2) < velocity_bounds[1]
    # A conserved number offset does not affect elastic energy balances in any frame.
    for u in config["moving_calorimeter_speeds"]:
        initial=observed_energy(3,1,p,u)+observed_energy(1,1,-p,u)+.37
        final=observed_energy(3,1,-p,u)+observed_energy(1,1,p,u)+.37
        assert abs(initial-final)<1e-13
    return {"heat_carrier_ready_tag":old["eligibility_per_ready_trial"],"head_on_numeric_witnesses":sample,
            "four_frame_derivative_errors_measurement_truncation_total":[obs,trunc,slope],
            "circle_analytic_denominator_lower":analytic_lower,"comparison_b_times_one_minus_b_upper":eps,
            "second_b_enclosure_for_zero_central_balances":bband,
            "untrained_asymmetric_second_outgoing_p_nominal_and_band":[qstar,roots],
            "second_kinetic_energy_nominal_and_band":[energy(1,1,qstar)-1,[lo,hi]],
            "asymmetric_competitor_for_b08":qcomp,"anisotropic_gradient_under_axis_reflection":grad,
            "open_interval_velocity_if_uniform_one_percent_defect_independently_established":velocity_bounds}


def tidy(x):
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,float):
        return 0. if abs(x)<1e-12 else float(f"{x:.10g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    target=HERE/"results.json"
    if args.check:
        assert result==read("results.json"),"Results changed"
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("1893",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
