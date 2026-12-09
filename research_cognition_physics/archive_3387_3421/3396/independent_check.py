"""Two thermal circles with one physical spatial exchange, exact finite charge insertions."""
import argparse
from decimal import Decimal as D, localcontext
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
CHARGES={"A":[1,1,5,6],"B":[1,2,3,7]}


def cosines(n):
    # cos(2*pi/n) from pi/2 by exact half-angle identities.
    c=D(0)
    for _ in range(n.bit_length()-3):
        c=((1+c)/2).sqrt()
    values=[D(1),c]
    for _ in range(2,n):
        values.append(2*c*values[-1]-values[-2])
    return values


def ratio(n,period,native,join):
    k=D(".124")
    gapdisc=(1-4*k*k).sqrt()
    r=(2*k/(1+gapdisc))**period
    cos=cosines(n)
    d=[[1+r*r-2*r*cos[(q*j)%n] for q in native] for j in range(n//2+1)]
    link=(k*(1-r*r)/gapdisc)**2 if join else D(0)
    sum0=sum6=D(0)
    for i,a in enumerate(d):
        for j in range(i+1):
            mult=(1 if i in (0,n//2) else 2)*(1 if j in (0,n//2) else 2)*(1 if i==j else 2)
            weight=D(mult)
            for x,y in zip(a,d[j]):
                weight/=x*y-link
            sum0+=weight
            sum6+=weight*cos[6*i%n]*cos[6*j%n]
    return sum6/sum0


def run():
    with localcontext() as ctx:
        ctx.prec=70
        measurements={}
        for name,charges in CHARGES.items():
            records=[]
            for period in (4,6,8):
                w64=ratio(64,period,charges,True)
                w128=ratio(128,period,charges,True)
                open_rung=ratio(128,period,charges,False)
                assert abs(w64/w128-1)<1e-10
                k=.124
                r=math.exp(-period*math.acosh(1/(2*k)))
                s=(-math.log(r)-2)/max(native for native in charges)
                ell=k*k*(1-r*r)**2/(1-4*k*k)
                minimum=(1-math.exp(-2))**2*(1-r)**2-ell
                z_lower=(1+r)**-16
                ez=4*minimum**-4/math.expm1(128*s)
                bound=(1+math.cosh(6*s))*ez/z_lower
                records.append({"time_period":period,"source_pair_with_rung":float(w128),
                                "relative_64_minus_128":float(w64/w128-1),"source_pair_no_rung":float(open_rung),
                                "rung_ratio":float(w128/open_rung),"pair_free_energy":-math.log(w128)/period,
                                "analytic_128_grid_bound":bound})
            measurements[name]=records
        eps=math.acosh(1/(2*.124))
        return {"time_only_particle_gap":eps,"gauge_external_charges":[6,-6],
                "two_site_neutralization_threshold_A_and_B":[2*eps,4*eps],"measurements":measurements}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-45)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    target=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(target.read_text(encoding="utf8")))
        print("3396 two-source thermal-circle compact projection verified")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
