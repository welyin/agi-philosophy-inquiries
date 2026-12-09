"""Test the nonabelian singlet pair by a current Ward identity on the double cover."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def epsilon(a,b,c):
    if len({a,b,c})<3:
        return 0
    return (b-a)*(c-a)*(c-b)//2


def current_four(colors,q):
    # The two simple poles give i^2=-1; two-point normalization is 1/2.
    total=F(0)
    for j in (1,2,3):
        x,y=[i for i in (1,2,3) if i!=j]
        if colors[0]==colors[j] and colors[x]==colors[y]:
            total+=F(1,4)/((q[0]-q[j])*(q[x]-q[y]))**2
        for e in range(3):
            rest=list(colors[1:])
            rest[j-1]=e
            numerator=epsilon(colors[0],colors[j],e)*epsilon(*rest)
            total-=F(numerator,2)/((q[0]-q[j])*(q[1]-q[2])*(q[1]-q[3])*(q[2]-q[3]))
    return total


def normalized(zroot,wroot):
    u,v=F(zroot),F(wroot)
    z,w=u*u,v*v
    q=[u,-u,v,-v]
    jacobian=F(1,16)/(z*w)
    full=jacobian*sum(current_four((a,a,b,b),q) for a in range(3) for b in range(3))
    mean_product=F(9,1024)/(z*w)**2
    vacuum=F(3,4)/(z-w)**4
    result=(full-mean_product)/vacuum
    coset=1+F(3,8)*(z-w)**2/(z*w)
    assert result==coset
    return {"base_points":[int(z),int(w)],"nonabelian_connected_ratio":str(result),
            "unit_abelian_connected_ratio":str(1+F(1,8)*(z-w)**2/(z*w))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=[normalized(1,n) for n in (2,3,4)]
    if args.check:
        assert json.loads((HERE/"independent_results.json").read_bytes())==result
        print("3157 nonabelian cover and coset agree exactly")
    else:
        print(json.dumps(result,indent=2))
