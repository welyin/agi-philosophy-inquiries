"""Two finite thermal windows with different charge carriers and denominators."""
import argparse
import bisect
import json
import math
from pathlib import Path


def integrate(fn, a, b, n=2048):
    dx = (b-a)/n
    return dx/3 * (fn(a)+fn(b)+math.fsum((2 if i%2==0 else 4)*fn(a+i*dx)
                                           for i in range(1, n)))


def run():
    # Annala & Rummukainen (2023), eq. 26 and text below eq. 26.
    gstar, mpl, alpha = 106.75, 1.22e19, .1015
    def kernel(t):
        hubble = math.sqrt(4*math.pi**3*gstar/45)*t*t/mpl
        return math.exp(.86*t-153.1)/(alpha*hubble)
    def survival(t):
        return math.exp(-integrate(kernel, 130, t))
    windows = [(136,137.75), (138.25,140)]
    central = [survival(lo)-survival(hi) for lo, hi in windows]
    edge_lower = [survival(lo+.05)-survival(hi-.05) for lo, hi in windows]
    # Independent ODE march from high to low, with constant target on each cell.
    for (lo,hi), target in zip(windows, central):
        b = 0.
        step = 1/512
        for j in range(int((hi-130)/step)):
            t = hi-(j+.5)*step
            damp = -math.expm1(-kernel(t)*step)
            b += (int(lo<t<hi)-b)*damp
        assert abs(target-b)<2.e-7
    assert all(x>0 for x in edge_lower)
    # Bodeker & Schroeder (2019), Table 1 full column. Interpolate a stated
    # dimensionless kinetic factor; no extrapolation across the EW crossover.
    temperatures = (1.e3, 4.e3, 1.6e4, 6.4e4, 2.56e5)
    values = (.00175, .00170, .00165, .00162, .00159)
    teq = 8.5e4
    def tab(t):
        k = min(len(values)-2, max(0,bisect.bisect_right(temperatures,t)-1))
        w = math.log(t/temperatures[k])/math.log(temperatures[k+1]/temperatures[k])
        return (1-w)*values[k]+w*values[k+1]
    def integrand(t):
        return teq*tab(t)/tab(teq)/t**2
    optical = integrate(integrand, 1000, 4000)+integrate(integrand, 4000,10000)
    envelope = .5*teq*(1/1000 - 1/10000)
    assert optical >= envelope
    # Identical separate increments (each sign equiprobable) can diffuse at
    # different rates in the physically relevant W-Y combination.
    diffusions = {}
    for match in (0., .5, .75, 1.):
        outcomes = [(1,1,match/2),(-1,-1,match/2),(1,-1,(1-match)/2),(-1,1,(1-match)/2)]
        cross = sum(w*y*p for w,y,p in outcomes)
        diff = sum((w-y)**2*p for w,y,p in outcomes)
        assert diff == 2-2*cross
        diffusions[str(match)] = {"cross":cross, "W_minus_Y":diff}
    return {"late_2023_fit_central_temperature_windows_GeV": windows,
            "late_target_weights": [round(x,8) for x in central],
            "late_endpoint_error_0p05_GeV_only_lower_weights": [round(x,8) for x in edge_lower],
            "late_max_absolute_error_floor_for_any_single_temperature_central_fit_units_of_pulse":
                round(min(edge_lower),8),
            "early_right_handed_excess_window_GeV": [1000,10000],
            "early_exposure_if_constant_he_normalised_at_Teq_and_logT_interpolation": round(optical,6),
            "early_exposure_lower_bound_if_half_envelope": envelope,
            "corresponding_upper_memory_fraction": float(f"{math.exp(-envelope):.9g}"),
            "unit_increment_examples_by_same_sign_probability": diffusions,
            "scope": "Two different linear theories. No lattice rows inferred from plots. Pulse normalisation, field, cooling and susceptibility inputs must be carried with each calculation."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    path = Path(__file__).with_name("independent_results.json")
    serial = json.dumps(result, indent=2) + "\n"
    if parser.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(serial):
            raise SystemExit("2263 independent rates differ")
    else:
        path.write_text(serial, encoding="utf-8")
    print("2263 independent kinetic windows checked")
