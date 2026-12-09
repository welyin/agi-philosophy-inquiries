"""Finite shell radar and timelike circular-orbit test, without a bending integral."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def shell(r1,r2,panels):
    n1=math.sqrt(1-2/r1)
    nodes,weights=np.polynomial.legendre.leggauss(48)
    r=(r1+r2)/2+(r2-r1)*nodes/2
    n=np.sqrt(1-2/r)
    w=1/(r-2)
    # Actual proper round trip on inner static clock, areal endpoints, GM=c=1.
    candidate=n1*(r2-r1)*np.dot(weights,(1+w)/n)
    gr_exact=2*n1*((r2-r1)+2*math.log((r2-2)/(r1-2)))
    gr_quadrature=n1*(r2-r1)*np.dot(weights,1/n**2)
    assert abs(gr_exact-gr_quadrature)<2e-12
    grid=np.linspace(r1,r2,panels+1)
    g=n1/np.sqrt(1-2/grid)
    h=(r2-r1)/panels
    simpson=h/3*(g[0]+g[-1]+4*sum(g[1:-1:2])+2*sum(g[2:-1:2]))
    from_clocks=4*simpson-2*(r2*g[-1]-r1*g[0])
    quadrature_error=4*(r2-r1)*h**4/180*n1*48/(r1-2)**5
    assert abs(from_clocks-candidate)<=quadrature_error+1e-12
    clock_error=1e-6*(4*(r2-r1)+2*r2)
    clock_timing_error=quadrature_error+clock_error+1e-4
    assert (from_clocks-gr_exact)>clock_timing_error
    wi=1/(r1-2)
    return dict(radii=[r1,r2],clock_nodes=panels+1,proper_GR_echo=gr_exact,
                candidate_echo_at_identical_lapse=candidate,extra_echo=candidate-gr_exact,
                candidate_from_sampled_redshifts=from_clocks,simpson_error_bound=quadrature_error,
                illustrative_combined_absolute_error=clock_timing_error,
                local_circular_speed_squared=wi,GR_radial_length_slope=math.sqrt(1+2*wi),
                candidate_radial_length_slope=1+wi,local_slope_excess=wi**2/(1+wi+math.sqrt(1+2*wi)))


def massive_ports(masses):
    w=1/38
    dispersion=-1/(4*max(masses)**2)
    rows=[]
    for m in masses:
        discriminant=(1-w)**2+4*(2-w)*dispersion*w*m*m
        p2=2*w*m*m/(1-w+math.sqrt(discriminant))
        energy=math.sqrt(m*m+p2+dispersion*p2**2)
        vg=math.sqrt(p2)*(1+2*dispersion*p2)/energy
        assert abs(math.sqrt(p2)*vg/energy-w)<1e-14
        rows.append(dict(mass=m,proper_momentum=math.sqrt(p2),group_speed_squared=vg**2,
                         correctly_calibrated_log_lapse_slope=math.sqrt(p2)*vg/energy,
                         apparent_GR_minus_candidate_radial_slope=math.sqrt(1+2*w)-(1+vg**2)))
    return dict(common_quartic_coefficient=dispersion,radius=40.,samples=rows)


def run():
    material=json.loads((HERE.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    return dict(units="GM=c=1; all echoes in proper inner-clock units",
                first_order_mass_and_entire_local_lapse_matched=True,
                inverse_normalized_clock_error=1e-6,echo_error=1e-4,
                shells=[shell(r,1.5*r,8) for r in (40.,80.,160.)],
                finite_momentum_contrast=massive_ports(sorted(material["masses"])))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=2e-10,abs_tol=5e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    record=run()
    path=HERE/"independent_results.json"
    if args.check:
        compare(record,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3459 independent")
    else:
        path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")
