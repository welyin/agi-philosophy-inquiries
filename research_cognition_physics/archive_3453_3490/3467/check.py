"""Neutral spin reference coupled to the finite-band material via a common pump reading."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NODES, WEIGHTS = np.polynomial.legendre.leggauss(40)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def base(n, pump, i0, iw):
    scale = np.sqrt(2*(1+n*n))
    b, d = (1+n)/scale, (n-1)/scale
    bp, dp = -d/(1+n*n), b/(1+n*n)
    return 2*pump+2*(i0*(b+n*bp)**2+iw*(d+n*dp)**2)


def extra(n, v, j):
    return 2*j*v/(1+v*n*n)**2


def harmonic(n, stiffness):
    grid = 1+(n-1)*(NODES+1)/2
    return (n-1)*float(WEIGHTS@np.sqrt(stiffness(grid)/stiffness(1.)))/2


def exterior(u, stiffness):
    n = 1-u
    for _ in range(6):
        n -= (harmonic(n, stiffness)+u)/np.sqrt(stiffness(n)/stiffness(1.))
    return n


def spin_chain(n, v, delta, j):
    # One neutral, two-role excitation per site. SWAP moves both roles as one qubit.
    length = len(n)
    labels = np.arange(2**length)
    h = np.zeros((len(labels), len(labels)))
    for site, rate in enumerate(n):
        bit = (labels >> site) & 1
        h[labels, labels] += delta*np.where(bit, 1., v*rate*rate)
        h[labels, labels ^ (1 << site)] -= delta*np.sqrt(v)*rate
        other = (site+1) % length
        unequal = bit != ((labels >> other) & 1)
        flipped = labels[unequal] ^ ((1 << site)+(1 << other))
        h[labels[unequal], labels[unequal]] += j
        h[labels[unequal], flipped] -= j
    return h


def finite(cfg, v, delta, j):
    rows = []
    for length in cfg["lengths"]:
        q = 2*np.pi/length
        lap = 4*np.sin(q/2)**2
        gap = delta*(1+v)
        line = gap+j*lap
        derivative_squared = v/(1+v)**2
        kernel = 2*derivative_squared*gap*j*lap/line
        row = dict(length=length, line=line, reference_kernel=kernel,
                   kernel_over_lattice_gradient=kernel/lap,
                   fraction_of_long_wave=gap/line)
        if length == cfg["spectral_length"]:
            pattern = np.cos(q*np.arange(length))
            zero = np.linalg.eigvalsh(spin_chain(np.ones(length),v,delta,j))[0]
            hstep = cfg["amplitude"]
            n = 1+hstep*pattern
            n /= np.sqrt(np.mean(n*n))
            lowest = np.linalg.eigvalsh(spin_chain(n,v,delta,j))[0]
            raw = float(4*(lowest-zero)/(length*hstep*hstep))
            assert abs(raw-kernel)<8e-6
            row["all_spin_configurations"] = 2**length
            row["complete_ground_curvature"] = raw
        rows.append(row)
    return rows


def run(cfg):
    previous = read(HERE/cfg["finite_band"])["integrals"][-1]
    i0, iw = previous["I0"], previous["Iw"]
    z0, z1 = previous["Z"], previous["dZ"]
    pump = read(HERE/cfg["pump"])["pump_hopping_times_n0"]
    v, delta = cfg["t_squared"], cfg["Delta"]
    slope = 4*v/(1+v)
    w = (2*z0+z1)/(slope-2)
    j = w*(1+v)**2/(2*v)
    z2 = i0/4-5*iw/4
    r2 = w*(-slope+24*v*v/(1+v)**2)
    def stiff(n):
        return base(n, pump, i0, iw)+extra(n,v,j)
    total = z0+w
    dtotal = z1-slope*w
    beta = 0.5-dtotal/(4*total)
    assert abs(beta-1)<1e-14
    second = z2+r2
    d = .0003
    check_second = (stiff(1+d)+stiff(1-d)-2*stiff(1))/d**2
    assert abs(check_second-second) < 8e-6
    cubic = second/(12*total)-(dtotal/total)**2/6
    clocks = []
    for u in cfg["source_over_radius"]:
        n = exterior(u,stiff)
        schwarz = (1-u/2)/(1+u/2)
        clocks.append(dict(source_over_radius=u, pump_clock=n, schwarzschild=schwarz,
                           difference=n-schwarz,
                           reference_gap_ratio=(1+v*n*n)/(1+v),
                           cubic_estimate=(n-1+u-0.5*u*u)/u**3))
    mismatch = []
    for gain in cfg["gain_ratios"]:
        zb = z0+gain*w
        beta_shifted = .5-(z1-gain*slope*w)/(4*zb)
        mismatch.append(dict(J_over_setting=gain, beta=beta_shifted,
                             second_bend_over_pi=5.75-2*beta_shifted))
    return dict(t_squared=v, independently_required_exchange=j, bare_reference_gap=delta*(1+v),
                added_Z=w, original_Z=z0, original_derivative=z1,
                combined_Z=total, combined_first=dtotal, combined_second=second,
                base_second=z2, fd_combined_second=check_second, beta=beta,
                second_bend_over_pi=5.75-2*beta,
                N_cubic=cubic, schwarzschild_cubic=-.25,
                calibrations=mismatch, finite_reference=finite(cfg,v,delta,j), clocks=clocks)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,abs_tol=3e-7,rel_tol=2e-8)
    return a==b


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    checking=p.parse_args().check
    rows=run(read(HERE/"inputs.json"))
    path=HERE/"results.json"
    if checking:
        assert close(rows,read(path)), "results mismatch"
    else:
        path.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
    print("3467 OK")
