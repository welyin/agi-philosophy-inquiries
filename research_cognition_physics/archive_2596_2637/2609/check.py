"""Elastic charged-probe transport conditioned on a finite compensated Wilson-loop read."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def envelope(x):
    if abs(x) < 1e-4:
        return 1-x*x/6+7*x**4/360, -x/3+7*x**3/90, -1/3+7*x*x/30
    f = x/math.sinh(x)
    slope = 1/math.tanh(x) - 1/x
    return f, -f*slope, f*(1 + 2/math.sinh(x)**2 - 2/(x*math.tanh(x)))


def langevin(x):
    f, derivative, _ = envelope(x)
    return -derivative/f


def invert_monotone(target, function, lo, hi):
    if not function(lo) <= target <= function(hi):
        raise ValueError("measurement is outside the stated inversion interval")
    for _ in range(72):
        mid = (lo + hi)/2
        if function(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def moments(x, phase, field):
    f, fp, fpp = envelope(x)
    z = field*cmath.exp(1j*phase)
    return [(1 + f*z.real)/2, fp*z.imag/2, (1/3-fpp*z.real)/2]


def quadrature(x, phase, field, ymax, panels):
    if panels % 2:
        raise ValueError("Simpson integration requires an even number of intervals")
    dy = 2*ymax/panels
    totals = [0.0, 0.0, 0.0]
    for i in range(panels+1):
        y = -ymax + i*dy
        s = math.exp(-abs(y))
        fd = s/(1+s)**2
        weight = 1 if i in (0,panels) else 4 if i%2 else 2
        t = (1 + (field*cmath.exp(1j*(phase+x*y/math.pi))).real)/2
        for j in range(3):
            totals[j] += weight * fd * t * (y/math.pi)**j
    return [a*dy/3 for a in totals]


def harmonics(readings):
    return [complex(readings[0][j]-readings[2][j], readings[3][j]-readings[1][j])
            for j in range(3)]


def currents(x, phase, z):
    m0,m1,m2 = moments(x,phase,z)
    return {"G_over_q2_h":m0, "S_over_pi_kB_q":m1/m0,
            "Kopen_over_pi2_kB2T_h":m2-m1*m1/m0}


def canonical(v):
    if isinstance(v, dict):
        return {k:canonical(a) for k,a in v.items()}
    if isinstance(v, (list,tuple)):
        return [canonical(a) for a in v]
    if isinstance(v, complex):
        return [canonical(v.real),canonical(v.imag)]
    if isinstance(v, float):
        return float(format(v,".11g")) if abs(v)>1e-13 else 0.0
    return v


def calculate(data):
    faces = data["nx"]*data["ny"]
    width = data["width_L"]
    angle = 2*math.pi/faces
    nonroot = cmath.exp(1j*angle)*math.cos(math.pi/(width+1))
    root = cmath.exp(1j*angle)*abs(nonroot)**(faces-1)
    phases = [i*math.pi/2 for i in range(4)]
    moment_runs = []
    largest_integral_residual = 0.0
    for x in data["temperature_x_examples"]:
        H = harmonics([moments(x,ph,root) for ph in phases])
        ratio = H[1]/(1j*H[0])
        x_fit = invert_monotone(ratio.real,langevin,-20,20)
        f, _, fpp = envelope(x_fit)
        assert abs(ratio.imag)<1e-13 and abs(x_fit-x)<1e-10
        assert abs(H[2] + H[0]*fpp/f)<1e-10
        for ph in phases:
            exact = moments(x,ph,root)
            for n in data["quadrature_intervals"]:
                integral = quadrature(x,ph,root,40,n)
                largest_integral_residual = max(largest_integral_residual,
                    max(abs(a-b) for a,b in zip(exact,integral)))
        moment_runs.append({"x":x,"H_in_M_units":H,"real_thermal_ratio":(H[2]/H[0]).real,
                            "fitted_x":x_fit,"response_at_phase_zero":currents(x,0,root)})
    assert largest_integral_residual < 5e-12
    # Recover timing error using the ratio inequality and monotonicity.
    H0,H1,_=harmonics([moments(1,ph,root) for ph in phases])
    e0,e1=data["error_harmonic_0"],data["error_harmonic_1"]
    r=(H1/(1j*H0)).real
    radius=(e1+abs(r)*e0)/(abs(H0)-e0)
    x_box=[invert_monotone(r+t*radius,langevin,-20,20) for t in (-1,1)]
    thermal_ratio_box=[]
    for x in reversed(x_box):
        f,_,fpp = envelope(x)
        thermal_ratio_box.append(-fpp/f)
    # Two paid extra route schedules. The random-phase complement has zero first harmonic.
    alpha = data["delayed_fraction_for_counterexample"]
    f0,_,fpp0 = envelope(0)
    f1,fp1,fpp1 = envelope(1)
    f2,fp2,fpp2 = envelope(2)
    w2=alpha*fp1/fp2
    w0=(alpha*f1-w2*f2)/f0
    assert w0>=0 and w2>=0 and w0+w2<=1
    assert abs(alpha*f1 - w0*f0 - w2*f2)<1e-14
    assert abs(alpha*fp1 - w2*fp2)<1e-14
    counter_heat=[-alpha*fpp1,-w0*fpp0-w2*fpp2]
    count_bound=8*(width-1)+4
    success=1-2*count_bound/data["read_bank_levels"]
    y=data["box_in_kBT"]
    tails=[2*math.exp(-y)*math.factorial(j)*sum(y**k/math.factorial(k) for k in range(j+1))
           /math.pi**j for j in range(3)]
    inflect=invert_monotone(0,lambda x: envelope(x)[2]/envelope(x)[0],0,4)
    # The uncalibrated ordinary path phase can compensate a true field reversal at every energy.
    for ph in phases:
        for x in (1,2):
            mirror=moments(x,ph+2*angle,root.conjugate())
            assert max(abs(a-b) for a,b in zip(mirror,moments(x,ph,root))) < 2e-15
    return canonical({"root_overlap":root,"nonroot_overlap":nonroot,"root_magnitude":abs(root),
            "single_accepted_read":{"max_energy_steps":count_bound,"read_acceptance":success,
                                    "preparation_and_read_acceptance":0.75*success},
            "four_phase_runs":moment_runs,"thermal_ratio_zero_x":inflect,
            "timing_with_harmonic_errors":{"error_ratio":radius,"x_interval":x_box,
                                           "thermal_ratio_interval":thermal_ratio_box},
            "alternative_two_delay_router":{"probabilities_zero_double_random":[w0,w2,1-w0-w2],
                                           "H2_over_field_for_each_schedule":counter_heat,
                                           "abs_H2_difference":abs(root)*abs(counter_heat[1]-counter_heat[0])},
            "wide_band_moment_tail_bounds":tails,
            "independent_numerical_quadrature_pass_5e_minus12":largest_integral_residual<5e-12})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    result=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    output=json.dumps(result,indent=2,sort_keys=True)+"\n"
    path=HERE/"results.json"
    if opts.check:
        if path.read_text(encoding="utf8")!=output:
            raise SystemExit("2609 stored results differ")
    else:
        path.write_text(output,encoding="utf8")
    print("2609 primary",hashlib.sha256(output.encode()).hexdigest()[:12])
