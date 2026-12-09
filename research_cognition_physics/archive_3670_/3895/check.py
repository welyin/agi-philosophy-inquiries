"""Recover an axial source field and a third range from two tagged ranges."""
import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"), parse_float=D)

def ranges(x, z, L):
    return tuple((x*x + (z-k*L)**2).sqrt() for k in range(3))

def projected(a,b,L):
    return (a*a-b*b+L*L)/(2*L)

def third(a,b,L):
    return (2*b*b-a*a+2*L*L).sqrt()

def field(a,b,L):
    return projected(a,b,L)/a**3

def field_bound(a,b,L,eps):
    # At both endpoints of every registered box L>a, and field increases with L and decreases with b.
    assert L-eps > a+eps and b-eps>0
    ends=[]
    for B,H in ((b+eps,L-eps),(b-eps,L+eps)):
        args=[a-eps,a+eps]
        stationary=3*(B*B-H*H)
        if stationary>0 and args[0]**2<stationary<args[1]**2:
            args.append(stationary.sqrt())
        ends.append([field(A,B,H) for A in args])
    return min(ends[0]),max(ends[1])

def increment_error(before,after,L,bias,drift):
    # x=(a,b,L). Bound the gradient on the full box and its change along the true increment.
    a0,b0=before[:2]
    a1,b1=after[:2]
    amin=min(a0,a1)-bias-drift
    bmin=min(b0,b1)-bias-drift
    bmax=max(b0,b1)+bias+drift
    low=L-bias-drift
    high=L+bias+drift
    diff=max(abs(high**2-bmin**2),abs(low**2-bmax**2))
    grad=[1/(2*low*amin**2)+3*diff/(2*low*amin**4),
          bmax/(low*amin**3),1/(2*low**2*amin)+(1+bmax**2/low**2)/(2*amin**3)]
    aa=1/(low*amin**3)+6*diff/(low*amin**5)
    ab=3*bmax/(low*amin**4)
    aL=1/(2*low**2*amin**2)+3*(1+bmax**2/low**2)/(2*amin**4)
    bb=1/(low*amin**3)
    bL=bmax/(low**2*amin**3)
    # Registered baseline change is zero; its unmeasured drift is included in drift.
    initial=bias*((aa+ab+aL)*abs(a1-a0)+(ab+bb+bL)*abs(b1-b0))
    return initial,drift*sum(grad)


def third_increment_bound(before,after,L,bias,drift):
    amin,bmin=tuple(min(a,b)-bias-drift for a,b in zip(before[:2],after[:2]))
    amax,bmax=tuple(max(a,b)+bias+drift for a,b in zip(before[:2],after[:2]))
    low,high=L-bias-drift,L+bias+drift
    cmin=(2*bmin**2-amax**2+2*low**2).sqrt()
    vector=[amax,2*bmax,2*high]
    grad=sum(vector)/cmin
    hessian_column_sums=[d/cmin+x*sum(vector)/cmin**3 for d,x in zip([1,2,2],vector)]
    motion=[abs(a-b) for a,b in zip(before[:2],after[:2])]
    return drift*grad+bias*sum(h*d for h,d in zip(hessian_column_sums,motion))


def bisect(lo,hi,accept):
    assert accept(lo) and not accept(hi)
    for _ in range(110):
        mid=(lo+hi)/2
        if accept(mid): lo=mid
        else: hi=mid
    return (lo+hi)/2

def compute(c):
    old=read(c["old"])
    mat=read(c["material"])
    L=D(read(c["baseline_from"])["outer_probe_m"])
    R=old["R_m"]
    g=mat["G_SI"]
    mass=D(mat["ordinary_proof_mass_kg_per_pod"])
    nm=D("1e-9")
    pm=D("1e-12")
    d=old["ordinary_mass_fixed_com"]["north_radial_inward_nm"]*nm
    phi=(1+D(5).sqrt())/2
    nz=phi/(1+phi*phi).sqrt()
    nx=(1-nz*nz).sqrt()
    raw=[((R*nx,R*nz),((R-d)*nx,(R-d)*nz)),((R,D(0)),(R,nz*d))]
    links=[]
    holdout=[]
    for start,finish in raw:
        before,after=ranges(*start,L),ranges(*finish,L)
        links.append((before,after))
        changes=[(u-v)/nm for u,v in zip(after,before)]
        forecast=(third(*after[:2],L)-third(*before[:2],L))/nm
        assert abs(forecast-changes[2])<D("1e-49")
        holdout.append({"delta_A_B_C_nm":changes,"forecast_delta_C_nm":forecast,
                        "delta_C_deterministic_error_nm":third_increment_bound(before,after,L,
                            D(c["static_range_bias_m"]),D(c["range_increment_error_pm"])*pm)/nm})
    scale=2*mass*g  # opposite azimuthal member of each pair
    nominal=scale*sum(field(*e[:2],L)-field(*s[:2],L) for s,e in links)
    def error(eps):
        lo=hi=D(0)
        for s,e in links:
            slo,shi=field_bound(*s[:2],L,eps)
            elo,ehi=field_bound(*e[:2],L,eps)
            lo+=elo-shi
            hi+=ehi-slo
        return max(nominal-scale*lo,scale*hi-nominal)
    initial_bias_term=D(0)
    increment_term=D(0)
    for start,finish in links:
        A,B=increment_error(start,finish,L,D(c["static_range_bias_m"]),D(c["range_increment_error_pm"])*pm)
        initial_bias_term+=scale*A
        increment_term+=scale*B
    eps=c["per_range_bound_pm"]
    maxeps=bisect(D(0),nm,lambda t:error(t)<D(c["allowed_error_fraction"])*nominal)
    # Same two external fiducials, same individual body center, fixed background with a changing second moment.
    h0=D(c["half_separation_m"])
    def internal_field(h):
        return g*mass*nz*(1/(R-h)**2+1/(R+h)**2)
        # Two high-latitude bodies, each with two equal pieces.
    h1=bisect(h0,2*h0,lambda h:internal_field(h)-internal_field(h0)<nominal)
    assert D(c["half_kg_sphere_radius_m"])<h0<h1<1
    H,T=D(c["pulse_center_spacing_s"]),D(c["pulse_width_s"])
    assert 0<T<H
    J=mass*d/(H-T/4)
    # Area and first moment of the three constant force pulses for one mass.
    centers=[T/2,T/2+H,T/2+2*H]
    weights=[1,-2,1]
    assert sum(weights)==0 and sum(w*t for w,t in zip(weights,centers))==0
    # Four positive sources at two endpoints. The (l+1)(l+2)/2 coefficient
    # bounds the full vector field of one Legendre moment outside a containing ball.
    center_floor=R-d
    truncation=[]
    for size in c["max_source_radii_m"]:
        t=D(size)/center_floor
        assert 0<t<D("0.01")
        def tail(n):
            k=n+1
            # Sum (l+1)(l+2) t^l / 2 for l >= k.
            series=t**k*((k+1)*(k+2)/(2*(1-t))
                         +(2*k+3)*t/(2*(1-t)**2)
                         +t*(1+t)/(2*(1-t)**3))
            return 8*g*mass/center_floor**2*series
        n=1
        while tail(n)>D(c["multipole_tail_fraction"])*nominal:
            n+=1
        truncation.append({"size_m":size,"through_degree":n,"tail_over_signal":tail(n)/nominal,
                           "previous_degree_bound_over_signal":tail(n-1)/nominal})
    return {"relative_field_error_with_static_bias":{"fixed_bias_part":initial_bias_term/nominal,
                 "increment_part":increment_term/nominal,"bound":(initial_bias_term+increment_term)/nominal},
            "source_multipole_budget":truncation,
            "finite_internal_force_echo":{"impulse_J_N_s":J,"per_mass_absolute_impulse_N_s":4*J,
                                         "maximum_pair_kinetic_J":J*J/mass,
                                         "per_mass_midpoint_excursion_nm":J*(H-T/4)/mass/nm,
                                         "end_displacement_and_momentum":[0,0]},
            "field_from_two_ranges_m_s2":nominal,"reference_m_s2":old["field_difference_m_s2"],
            "third_station_predictions":holdout,
            "worst_absolute_field_error_at_pm":error(D(eps)*pm),"relative_error_at_pm":error(D(eps)*pm)/nominal,
            "sufficient_range_error_for_ten_percent_pm":maxeps/pm,
            "half_separation_before_m":h0,"half_separation_after_m":h1,
            "half_separation_change_um":(h1-h0)*D(1e6),
            "matched_hidden_field_m_s2":internal_field(h1)-internal_field(h0),
            "fiducial_ranges_changed_in_internal_counterexample":0}

def convert(v):
    if isinstance(v,dict):
        return {k:convert(x) for k,x in v.items()}
    if isinstance(v,list):
        return [convert(x) for x in v]
    return float(f"{v:.12g}") if isinstance(v,D) else v

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    with localcontext() as context:
        context.prec=85
        values=convert(compute(read("inputs.json")))
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==values
        print("3895 two-range reconstruction, third station and hidden second moment verified")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
