"""Two-sided energy and one outgoing null interval from the same moving-endpoint timing."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def integrate(c, n, beta, size):
    length = c["drive_duration"]
    amp = c["log_doppler_amplitude"]
    charge = c["central_charge"]
    nodes, weights = np.polynomial.legendre.leggauss(size)
    # Every half-cycle is separately integrated, including acceleration sign changes.
    times = np.concatenate([(i + (nodes + 1)/2)*length/(2*n) for i in range(2*n)])
    weights = np.tile(weights, 2*n) * length/(4*n)
    freq = n*math.pi/length
    sn, cs = np.sin(freq*times), np.cos(freq*times)
    q = np.exp(-amp*sn**4)
    kappa = 4*amp*freq*sn**3*cs
    kappa_prime = 4*amp*freq**2*(3*sn**2*cs**2-sn**4)
    g0 = charge/(48*math.pi)
    flux_vac = g0*(2*kappa_prime+kappa**2)
    incoming = math.pi*charge/(12*beta**2)
    span = float(weights @ q)
    net_right = float(weights @ (flux_vac+incoming*(q**2-q)))
    net_left = float(weights @ (-flux_vac/q+incoming*(1/q-1)))
    vac_right = float(g0 * (weights @ kappa**2))
    vac_left = float(g0 * (weights @ (kappa**2/q)))
    thermal_work = float(incoming * (weights @ ((q-1)**2*(1+1/q))))
    assert abs(net_left + net_right - vac_left - vac_right - thermal_work) < 1e-12
    delta_entropy = charge/6 * math.log(math.sinh(math.pi*span/beta)/math.sinh(math.pi*length/beta))
    return {"incident_right_duration":span,"drive_displacement":(span-length)/2,
            "vacuum_right":vac_right,"vacuum_left":vac_left,"bath_work":thermal_work,
            "right_change":net_right,"left_change":net_left,"drive_work":net_left+net_right,
            "chiral_interval_subtracted_entropy":delta_entropy}


def error(c,n,beta):
    dq, dk = c["q_error"], c["kappa_error"]
    length, amp = c["drive_duration"], c["log_doppler_amplitude"]
    lo, hi = math.exp(-amp)-dq, 1+dq
    kmax = 4*amp*n*math.pi/length * 3*math.sqrt(3)/16
    g0 = c["central_charge"]/(48*math.pi)
    eps2 = (2*kmax+dk)*dk
    # The 2*kappa' term leaves endpoint contributions with both signs in the error budget.
    right_v = g0*(length*eps2+4*dk)
    left_v = g0*(length*(eps2/lo+kmax**2*dq/lo**2)+4*dk/lo)
    j0 = math.pi*c["central_charge"]/(12*beta**2)
    jmax = math.pi*c["central_charge"]/(12*(beta-c["beta_error"])**2)
    right_g = length*(jmax*(2*hi+1)*dq + (jmax-j0)*(hi*hi+hi))
    left_g = length*(jmax*dq/lo**2 + (jmax-j0)*(1/lo+1))
    # Certify a separate composite midpoint sum of the integrated-by-parts expressions.
    panels = 262144
    t = (np.arange(panels)+0.5)*length/panels
    freq = n*math.pi/length
    s, co = np.sin(freq*t), np.cos(freq*t)
    q = np.exp(-amp*s**4)
    k = 4*amp*freq*s**3*co
    check_r = length*np.mean(g0*k*k+j0*(q*q-q))
    check_l = length*np.mean(g0*k*k/q+j0*(1/q-1))
    nominal = integrate(c,n,beta,48)
    assert abs(check_r-nominal["right_change"]) < 1e-9
    assert abs(check_l-nominal["left_change"]) < 1e-9
    kprime_bound = 16*amp*freq**2
    lipschitz = g0*(2*kmax*kprime_bound+kmax**3)/lo + jmax*(2*hi+1)*kmax/lo
    extra = c["energy_measurement_and_material_bias_per_side"] + length**2*lipschitz/(4*panels) + 1e-9
    return [right_v+right_g+extra, left_v+left_g+extra]


def lower_from_radar(c, order):
    # Finite data only: conservative estimate of the length integral, from a lower
    # derivative-free Riemann sum. Integrand increases toward the low-Doppler endpoint.
    log_lo = math.log(math.exp(-c["log_doppler_amplitude"]) + c["q_error"])
    log_hi = math.log(1 - c["q_error"])
    knots = np.linspace(log_lo, log_hi, 513)
    D = np.sum(np.diff(knots)*np.sqrt(1+np.exp(-knots[1:])))
    g0 = c["central_charge"]/(48*math.pi)
    # Cauchy for each half-cycle, then for the entire sum. Thermal work is nonnegative.
    safe_q = math.exp(-c["log_doppler_amplitude"])-c["q_error"]
    edge = 4*g0*c["kappa_error"]*(1+1/safe_q)
    return float(g0*(2*order*D)**2/c["drive_duration"]-edge)


def calculate(c):
    rows={}
    for n in c["cycles"]:
        rows[str(n)]={}
        for b in c["inverse_temperatures"]:
            r=integrate(c,n,b,96)
            coarse=integrate(c,n,b,48)
            assert all(abs(r[k]-coarse[k])<1e-12 for k in r)
            er=error(c,n,b)
            rows[str(n)][str(b)]={**r,"per_side_halfwidth":er,"work_halfwidth":sum(er)}
    def v(n,b,key): return rows[str(n)][str(b)][key]
    double=v(2,3,"drive_work")-v(1,3,"drive_work")-v(2,6,"drive_work")+v(1,6,"drive_work")
    assert abs(double)<1e-12
    for b in (3,6):
        assert abs(v(1,b,"chiral_interval_subtracted_entropy")-v(2,b,"chiral_interval_subtracted_entropy"))<1e-12
    lower=lower_from_radar(c,2)
    gap=lower - 2*c["energy_measurement_and_material_bias_per_side"] - v(1,6,"drive_work")-v(1,6,"work_halfwidth")
    assert gap>0
    assert v(1,3,"right_change")+v(1,3,"per_side_halfwidth")[0]<0
    assert v(2,3,"right_change")-v(2,3,"per_side_halfwidth")[0]>0
    return {"protocols":rows,"four_setting_closure_residual":double,
            "second_work_lower_from_endpoint_dopplers_only":lower,
            "minimum_separation_from_cold_single_cycle":gap}


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: verify(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): verify(a,b)
    else:
        assert math.isclose(x,y,rel_tol=2e-12,abs_tol=5e-14),(x,y)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=parser.parse_args()
    r=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    dest=HERE/"results.json"
    if args.write: dest.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    else:
        verify(r,json.loads(dest.read_bytes()))
        print("2955 independent radar, matched thermal accounts, interval entropy and finite data bound checked.")
