import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def collocation(n):
    modes = np.fft.fftfreq(n, 1/n)
    return np.fft.ifft(1j*modes[:, None]*np.fft.fft(np.eye(n), axis=0), axis=0).real


def bracket_test(n, a0, moduli, broken_d):
    z = 2*np.pi*np.arange(n)/n
    dz = 2*np.pi/n
    derivative = collocation(n)
    rod = 1.12 + .13*np.cos(z-.3)
    area = 1.18 + .19*np.sin(z) + .04*np.cos(2*z)
    shape = np.stack([np.sin((1+i%2)*z+.37*i) for i in range(4)], axis=1)
    p_rod = .4 + .22*np.sin(z-.5) + .2*np.cos(z)
    p_area = -.36 + .17*np.cos(2*z+.2)
    momentum = np.stack([.2+.35*np.cos((1+i%3)*z+.21*i) for i in range(4)], axis=1)
    lapse_n, lapse_m = np.cos(z), np.sin(z)
    w = lapse_n*(derivative@lapse_m) - lapse_m*(derivative@lapse_n)

    def coefficients(A):
        a = a0*(1+.15*(A-1))
        c = 1/a
        b = a/(2*A)
        d = -2*.15*a0/a**2-b*c/a
        k = A[:, None]**np.array([1., .8, 1.4, .6])*moduli
        return a, b, c, d, k

    def velocity(nl):
        a,b,_,_,k = coefficients(area)
        return [nl*(-a*p_area+rod*b*p_rod), -nl*a*p_rod,
                nl[:, None]*momentum/(rod[:, None]*k)]

    def raw(nl, variables, drift):
        L,A,X = variables
        a,b,c,d,k = coefficients(A)
        grad_area = derivative@A
        grad_x = derivative@X
        density = (-a*p_rod*p_area+.5*L*b*p_rod**2+c*(derivative@(grad_area/L))
                   +(d+drift)*grad_area**2/(2*L)
                   +np.sum(momentum**2/k+k*grad_x**2, axis=1)/(2*L)
                   +.03*L*A**2*np.cos(X[:, -1]))
        return dz*np.sum(nl*density)

    def directional(nl, velocity_fields, drift):
        eps = 1e-23
        displaced = [q+1j*eps*v for q,v in zip((rod,area,shape),velocity_fields)]
        return raw(nl, displaced, drift).imag/eps

    target = dz*np.sum(w/rod**2*(p_area*(derivative@area)
                    +np.sum(momentum*(derivative@shape), axis=1)-rod*(derivative@p_rod)))
    def full(drift):
        return directional(lapse_n,velocity(lapse_m),drift)-directional(lapse_m,velocity(lapse_n),drift)
    closed, broken = full(0.), full(broken_d)
    a = coefficients(area)[0]
    anomaly = -dz*np.sum(w*a*broken_d*p_rod*(derivative@area)/rod)
    assert abs(closed-target)<1e-8 and abs(broken-target-anomaly)<1e-8 and abs(anomaly)>1e-4
    return dict(target=target, direct=closed, discrepancy=closed-target,
                broken=broken, predicted_change=anomaly)


def integrate_slice(beta, end, steps, power):
    state = np.array([1., 0.])
    dz = end/steps
    def rhs(pair):
        A, slope = pair
        assert A>0
        return np.array([slope, slope**2/(4*A)-beta*A**power])
    for _ in range(steps):
        k1 = rhs(state)
        k2 = rhs(state+dz*k1/2)
        k3 = rhs(state+dz*k2/2)
        k4 = rhs(state+dz*k3)
        state += dz*(k1+2*k2+2*k3+k4)/6
    return state


def compute(cfg):
    prior = json.loads((HERE/cfg["prior"]).read_bytes())
    a0 = prior["u"]*prior["coupling"]**2
    moduli = np.array([prior["v"]]*2+cfg["matter_moduli"])
    beta, end = cfg["beta"], cfg["half_slab"]
    result = {str(n):bracket_test(n, a0, moduli, cfg["broken_d"]) for n in cfg["grids"]}
    data = {str(p):integrate_slice(beta, end, cfg["steps"], p).tolist() for p in cfg["area_powers"]}
    exact = np.cos(np.sqrt(3*beta/4)*end)**(4/3)
    assert abs(data["1"][0]-exact)<1e-9 and data["0"][0]+.01<data["2"][0]
    # Disjoint excitations of the same measured center energy, including a mixed input.
    weights = np.array([[1., 0., 0., 0.],[0., 1., 0., 0.],[0., 0., 1., 0.],[.1, .2, .3, .4]])
    slopes = np.sqrt(2*beta/a0*weights/moduli)
    measured = .5*np.sum(moduli*slopes**2, axis=1)
    response = [integrate_slice(a0*r,end,cfg["steps"],1)[0] for r in measured]
    assert max(abs(np.array(response)-exact))<1e-9
    return dict(a0=a0, c0=1/a0, bracket=result, center_loads=measured.tolist(),
                center_area_accelerations=(-a0*measured).tolist(), slopes=slopes.tolist(),
                areas_by_source=response, area_and_slope_by_power=data, analytic_end=exact)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
