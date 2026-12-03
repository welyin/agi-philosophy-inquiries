"""Finite upper and lower scattering windows for the same old rectangular contact."""
import math

import numpy as np


def finite_controller(n, pi, pf):
    # Measure length in slab widths, energy in hbar^2/(2mL^2).
    k0 = math.pi*math.sqrt((n*n+(n+1)**2)/2)
    g = math.pi**2*(2*n+1)/2
    lo, hi = 1.999*k0, 2.001*k0

    def phase(k):
        return 2*g/(math.sqrt(k*k+g)+math.sqrt(k*k-g))

    gamma = g/(lo*lo)
    s = math.sqrt(1-gamma)
    error = gamma**2/(s*(1+s)**2) + gamma**2/(4*(1-gamma))
    deviation = max(abs(phase(lo)-math.pi/2),abs(phase(hi)-math.pi/2))
    lower = 1 - deviation**2/2 - error
    ks = np.linspace(lo,hi,1001)
    def amplitudes(v):
        q=np.sqrt(ks**2-v)
        denom=np.cos(q)-1j*(ks**2+q**2)/(2*ks*q)*np.sin(q)
        t=np.exp(-1j*ks)/denom
        r=-1j*v/(2*ks*q)*np.sin(q)/denom
        assert np.max(abs(abs(t)**2+abs(r)**2-1))<1e-12
        return t,r
    tp,rp=amplitudes(g)
    tm,rm=amplitudes(-g)
    samples=tm.conj()*tp+rm.conj()*rp
    assert np.min(-samples.imag) >= lower
    # The bound uses no assumed distribution in the declared support.
    v=np.mean(samples)
    contrast=(pi-pf)/(2*math.sqrt(pi*pf))
    assert abs(v)<=1 and lower*contrast > 7
    mean_jump=(pi-pf)*(1-v.real)/2
    eigen=np.array([(pi+pf+abs((pi-pf)*v))/2,(pi+pf-abs((pi-pf)*v))/2])
    initial=np.array([pi,pf])
    entropy_delta=float(np.sum(initial*np.log(initial)-eigen*np.log(eigen)))
    assert entropy_delta>=0
    def fmt(x):
        return float(f"{float(x):.10g}")
    return {"n":n,"window_k_over_previous_k0":[1.999,2.001],
            "analytic_lower_abs_imag_overlap":fmt(lower),
            "minimum_R_on_m32_thermal_input":fmt(lower*contrast),
            "uniform_grid_mean_real":fmt(v.real),"uniform_grid_mean_imag":fmt(v.imag),
            "uniform_grid_mean_jump":fmt(mean_jump),
            "uniform_grid_material_entropy_increase_nats":fmt(entropy_delta)}
