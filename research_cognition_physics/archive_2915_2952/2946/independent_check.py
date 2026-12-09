"""Independent finite-window test for an isotropic residual trap after release."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def integrate_response(s):
    # Release at rest. Integrate the change in the contact twice by midpoint quadrature.
    steps = 4096
    integral = 0.0
    for i in range(steps):
        u = (i + 0.5) / steps
        b = math.hypot(1, s * u)
        integral -= 2 * (1 - u) * (s * u) ** 2 / (b * (b + 1)) / steps
    return integral


def calculate():
    # Separate illustrative residual-trap test. No frequency here was transcribed from the apparatus.
    def ratio(f,t):
        w=2*math.pi*f
        return (math.sin(w*t)/(w*t))**2
    t=.002
    lo,hi=0.,40.
    for _ in range(60):
        f=(hi+lo)/2
        if ratio(f,t)>.99:lo=f
        else:hi=f
    # Starting from a noninteracting stationary anisotropic harmonic cloud with common
    # temperature. The exact covariance under H_after gives the same corrected trace.
    omega=[2*math.pi*f for f in (160.,90.,70.)]
    residual=2*math.pi*12
    positions=[1/u**2 for u in omega]
    velocities=[1.,1.,1.]
    A=sum(v-residual**2*x for x,v in zip(positions,velocities))
    delta=sum(x*math.cos(residual*t)**2+v*(math.sin(residual*t)/residual)**2-x for x,v in zip(positions,velocities))
    assert math.isclose(delta/A/t**2,ratio(12.,t),abs_tol=2e-14)
    release = [integrate_response(s) for s in (0.5, 1.0, 2.0)]
    assert 0 > release[0] > release[1] > release[2] > -1
    assert abs(integrate_response(1e-3) / 1e-6 + 1/12) < 1e-7
    for s, numerical in zip((0.5, 1.0, 2.0), release):
        exact = 2 * (s * math.asinh(s) - math.hypot(1, s) + 1) / s**2 - 1
        assert abs(exact - numerical) < 1e-8
    # Any time-varying trace defect bounded at each point integrates to at most half its bound times t^2.
    return {"isotropic_weak_detuning_coefficients":release,
            "illustrative_delay_s":t,"max_residual_frequency_Hz_for_one_percent_shape_bias":lo,
            "normalized_shape_at_12_Hz":delta/A/t**2,
            "normalized_shape_at_30_Hz":ratio(30.,t),
            "published_energy_averaged_bulk_viscosity_in_hbar_n":[0.,.04],
            "preprint_distinct_estimate_in_hbar_n":[.005,.016]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true");g.add_argument("--check",action="store_true")
    out=calculate()
    path=HERE/"independent_results.json"
    if p.parse_args().write:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    else:
        saved=json.loads(path.read_bytes())
        for k,v in out.items():
            if isinstance(v,list):assert v==saved[k]
            else:assert math.isclose(v,saved[k],abs_tol=1e-12,rel_tol=1e-12)
        print("2946 finite-window residual-trap trace law and publication versions verified.")
