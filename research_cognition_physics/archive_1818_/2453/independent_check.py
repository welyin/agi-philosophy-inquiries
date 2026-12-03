"""Finite Kerr endpoint inversion, including absolute area errors."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def area(m, j):
    assert m > 0 and abs(j) < m*m
    return (m*m+math.sqrt(m**4-j*j))/2


def mass(a0, a2, e):
    d = a2-a0
    b = 4*e*a2
    c = 4*e*e*a2-d*(a2+a0)
    assert d > 0 and c < 0
    return -2*c/(b+math.sqrt(b*b-4*d*c))


def spin(m, a0, a1, e, ell):
    return (4*a1*((m+e)**2-a1)-4*a0*(m*m-a0)-ell*ell)/(2*ell)


def compute():
    e, ell, da = .01, .03, 1e-6
    m0, j0 = 1., .5
    a0,a1,a2 = area(m0,j0),area(m0+e,j0+ell),area(m0+2*e,j0)
    m=mass(a0,a2,e)
    j=spin(m,a0,a1,e,ell)
    assert abs(m-m0)<1e-12 and abs(j-j0)<1e-12
    assert abs(j*j-4*a0*(m*m-a0))<1e-12
    blind=area(m+2*e+.006,j+.012)
    assert abs(blind-area(1.026,.512))<1e-12
    mlo,mhi=mass(a0+da,a2-da,e),mass(a0-da,a2+da,e)
    assert 2*(a0-da)>mhi**2 and 2*(a2-da)>(mhi+2*e)**2
    assert 2*(a1-da)>(mhi+e)**2 and a1-da>a0+da
    jlo,jhi=spin(mlo,a0-da,a1+da,e,ell),spin(mhi,a0+da,a1-da,e,ell)
    for d0,d1,d2 in itertools.product((-da,da),repeat=3):
        mx=mass(a0+d0,a2+d2,e)
        jx=spin(mx,a0+d0,a1+d1,e,ell)
        assert mlo-1e-12<=mx<=mhi+1e-12 and jlo-1e-12<=jx<=jhi+1e-12
    opposite=area(m0+e,-j0+ell)
    assert area(m0,-j0)==a0 and area(m0+2*e,-j0)==a2
    assert opposite!=a1 and abs(spin(m,a0,opposite,e,ell)+j0)<1e-12
    return dict(round=2453,area_units="A/(16*pi), G=c=1",
                three_sections=[round(a,12) for a in (a0,a1,a2)],
                negative_spin_middle=round(opposite,12),absolute_error_per_section=da,
                inferred_mass_bounds=[round(v,12) for v in (mlo,mhi)],
                inferred_spin_bounds=[round(v,12) for v in (jlo,jhi)],
                fourth_section=round(blind,12),
                fourth_conservative_bounds=[round(area(mlo+.026,jhi+.012),12),round(area(mhi+.026,jlo+.012),12)])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    replay=parser.parse_args().check
    result=compute()
    path=HERE/"independent_results.json"
    if replay or path.exists():
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2453 independent",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
