"""Recover the optical sheet by a Volterra equation, then evaluate each translated cut."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def data():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    count=4*cfg["grid"]
    x=np.linspace(0,1,count+1)
    u=x-2
    dx=1/count
    f=np.zeros_like(x)
    d=np.zeros_like(x)
    mid=x[1:-1]
    prod=mid*(1-mid)
    f[1:-1]=np.exp(1-1/(4*prod))
    d[1:-1]=f[1:-1]*(1-2*mid)/(4*prod**2)
    def tail(a):
        return np.r_[np.cumsum(((a[:-1]+a[1:])*dx/2)[::-1])[::-1],0.]
    q=d**2/36000
    rad=np.ones_like(u)
    for _ in range(8):
        integrand=q*rad
        rad=1-tail(u*integrand)+u*tail(integrand)
    eta=-1-tail(1/rad**2)
    drf=np.gradient(rad*f,dx,edge_order=2)
    # Purely optical calculation: second differences on extended affine/flat tails.
    left=rad[0]-dx*tail(rad*q)[0]
    r2=np.diff(np.r_[left,rad,1.],n=2)/dx**2
    table=[]
    for h in cfg["terminal_positions"]:
        b=tail((h-u)*rad**2*d**2)[0]
        area=18000*tail((h-u)*(-2*rad*r2))[0]
        m=tail((h-eta)*rad**2*drf**2)[0]
        table.append([float(b),float(area),float(m)])
    assert np.max(abs(np.array(table[2])-(np.array(table[0])+table[1])/2))<1e-9
    # Independent tighter bound by parts using r''=-r f'^2/36000 and vanishing endpoint f.
    deficit=1-Fraction(499,500)**2
    bound=max(deficit+2*Fraction(1,1000)**2/(4*Fraction(499,500)**2),Fraction(1,36000))
    slope=np.array(table[1])-table[0]
    assert abs(slope[0]-slope[2]) < float(bound)*slope[0]
    return {"volterra_B_Y_M_at_three_endpoints":table,"slope_relative_by_parts":float(bound)}

if __name__=="__main__":
    opt=argparse.ArgumentParser()
    opt.add_argument("--write",action="store_true")
    d=data()
    reference=json.loads((HERE/"results.json").read_text(encoding="utf8"))
    np.testing.assert_allclose(d["volterra_B_Y_M_at_three_endpoints"],reference["three_endpoint_readings"],rtol=6e-6,atol=1e-6)
    path=HERE/"independent_results.json"
    if opt.parse_args().write:path.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(path.read_text(encoding="utf8"))
        for key,val in d.items():np.testing.assert_allclose(old[key],val,rtol=6e-6,atol=1e-8)
    print("2802: Volterra sheet, finite area, translated halfspaces and an independent slope bound")
