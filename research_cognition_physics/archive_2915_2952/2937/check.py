"""Use published numerical text, physical sensitivity intervals, and an independent radial model."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PI = math.pi


def row(caption, scale=1.0):
    x, dx = caption["x"], caption["dx"]
    c, dc = scale*caption["contact"], scale*caption["dc"]
    vdiff = [-xx*cc/(4*PI) for xx, cc in
             itertools.product((x-dx, x+dx), (c-dc, c+dc))]
    return dict(x=x, x_box=[x-dx,x+dx], contact=c, contact_box=[c-dc,c+dc],
                energy_slope_at_its_own_state=-c/(2*PI),
                slope_reported_width=dc/(2*PI),
                release_minus_trap=-x*c/(4*PI),
                release_minus_trap_box=[min(vdiff),max(vdiff)])


def unitary_widths(rf, design):
    c = rf["contact"]
    excursion = rf["dc"] + design["max_abs_contact_slope"]*(abs(rf["x"])+rf["dx"])
    lo,hi = c-excursion,c+excursion
    assert lo>0
    return dict(rf_transport_assuming_registered_L=[lo,hi],
                trap_slope_box=[-hi/(8*PI),-lo/(8*PI)],
                release_slope_box=[-3*hi/(8*PI),-3*lo/(8*PI)])


def finite_test(design):
    h=design["h"]
    m=design["max_abs_contact_curvature"]
    off=design["max_center_offset"]
    lips=design["max_abs_contact_slope"]
    curvature=m*h**3/(3*PI)
    shift=off*h*lips/PI
    errors=8*design["independent_each_v_and_r_energy_budget"]
    # Test the quadrature identity without differentiating an experimental energy.
    x,w=np.polynomial.legendre.leggauss(12)
    samples={}
    for label,c0,b,m2,center in [("affine_centered",2.13,1.,0.,0.),
                    ("quadratic_saturates_curvature",2.13,0.,m,0.),
                    ("affine_saturates_center",2.13,lips,0.,off)]:
        def contact(t): return c0+b*t+m2*t*t/2
        a,z=center-h,center+h
        integral=h*np.dot(w,contact(center+h*x))
        de=-integral/(2*PI)
        dv=de/2+(z*contact(z)-a*contact(a))/(8*PI)
        dr=de-dv
        raw=float(dr-3*dv)
        assert abs(raw)<=curvature+shift+2e-15
        samples[label]=dict(delta_v=float(dv),delta_release=float(dr),delta_release_minus_three_V=raw)
    assert abs(samples["quadratic_saturates_curvature"]["delta_release_minus_three_V"]+curvature)<2e-15
    assert abs(samples["affine_saturates_center"]["delta_release_minus_three_V"]+shift)<2e-15
    # Change the entropy along an affine, centered branch, while preserving the
    # on-state virial relation. de includes the independent integral of T ds.
    heat_in = .0003
    e0 = samples["affine_centered"]
    nonisentropic = ((e0["delta_release"]+heat_in/2)-3*(e0["delta_v"]+heat_in/2))
    assert abs(nonisentropic+heat_in)<2e-15
    return dict(curvature_bound=curvature,off_center_bound=shift,combined_model_radius=curvature+shift,
                four_measurement_radius=errors,total_radius=errors+curvature+shift,examples=samples,
                illustrative_dimensionless_entropy_heat_input=heat_in,
                corresponding_nonisentropic_combination=nonisentropic)


def radial_spectrum(size, rate):
    # Even oscillator eigenfunctions restricted to rho >= 0 with half-line normalization.
    contact_values=np.empty(size)
    contact_values[0]=math.sqrt(2)/PI**.25
    for n in range(1,size):
        contact_values[n] = -contact_values[n-1]*math.sqrt((2*n-1)/(2*n))
    n=np.arange(size)
    free=2*n+.5
    off=np.sqrt((2*n[:-1]+1)*(2*n[:-1]+2))/4
    position=np.diag(n+.25)+np.diag(off,1)+np.diag(off,-1)
    boundary=-np.outer(contact_values,contact_values)/2
    def ground(eta):
        e,basis=np.linalg.eigh(np.diag(free)+eta*boundary)
        vec=basis[:,0]
        v=float(vec@position@vec)
        return np.array([e[0],v,e[0]-v])
    slopes=(ground(rate)-ground(-rate))/(2*rate)
    exact=-np.array([1,.25,.75])/math.sqrt(PI)
    error=np.max(abs(slopes-exact))
    assert error < 2e-7
    return dict(size=size,step=rate,total_slope=float(slopes[0]),potential_slope=float(slopes[1]),
                release_slope=float(slopes[2]),maximum_error=float(error))


def run():
    data=json.loads((HERE/"inputs.json").read_bytes())
    rf=data["reported_rf"]
    momentum=data["reported_momentum_caption"]
    designs=data["design"]
    base=row(rf)
    rms_scale=data["author_rough_virial_accuracy_in_EF"]
    output=dict(
        rf=base,
        caption_used_once_if_already_corrected=row(momentum),
        caption_times_once_if_raw=row(momentum,data["ramp_multiplier"]),
        expected_scaled_rf_tail_coefficient=rf["contact"]/(2**1.5*PI**2),
        estimate_abs_x_for_nominal_virial_one_energy_width=4*PI*rms_scale/rf["contact"],
        extrapolation=unitary_widths(rf,designs),
        finite_centered_test=finite_test(designs),
        independent_two_body_oscillator=[radial_spectrum(n,h) for n in
           data["radial_relative_oscillator"]["even_basis_sizes"] for h in
           data["radial_relative_oscillator"]["central_difference_steps"]])
    assert data["range_r0_in_a0"]/data["typical_inverse_kF_in_a0"]<.03
    return output


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=3e-10,rel_tol=2e-9),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    output=HERE/"results.json"
    answer=run()
    if args.check:
        compare(answer,json.loads(output.read_bytes()))
        print("PASS: finite observables, signed virial and sweep, midpoint remainder, two-body radius")
    else:
        output.write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n",encoding="utf8")

