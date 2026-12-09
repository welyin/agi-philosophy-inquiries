"""A finite local writing track. Bound the full matter isometry and verify finite time evolution."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)


def fixed(h, time):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * time * e)) @ v.T


def structure(cfg, g):
    times = cfg["times"]
    T = times[-1]
    w = round(cfg["width_factor"]*g**(1/3))
    j = np.arange(-w,w+1)
    u = np.maximum(0., 1.-(j/w)**2)**cfg["envelope_power"]
    u /= np.linalg.norm(u)
    sx = np.linalg.norm(j*u)
    padded = np.pad(u, 2)
    dv = g*np.linalg.norm(np.diff(padded, n=2))
    sk = g*np.linalg.norm(padded[2:]-padded[:-2])
    d = (sx+T*dv+1)/(2*g)
    heads = [round(2*g*t) for t in times[1:-1]]
    assert all(2*g*t == b for t,b in zip(times[1:-1],heads)) and w<heads[0]
    reach = math.ceil(3*2*g*T)+cfg["edge_margin"]
    half = w+reach
    # Either evolution differs from the restriction of the infinite evolution by this norm.
    edge_log = math.log(2/(1-2*g*T/(reach+1)))+reach*math.log(math.e*2*g*T/reach)
    edge = math.exp(max(-690.,edge_log))
    tail = min(1., d/(T-times[-2]))
    return dict(hop=g, bandwidth=4*g, mean_initial_kinetic=2*g, rms_initial_kinetic=sk,
                width=w, sigma_position=sx, rms_velocity_error=dv, smear_time=d,
                sites=2*half+1, half=half, heads=heads, edge_bound_one_evolution=edge,
                free_final_wrong_side_sqrt_bound=tail), j, u


def rational_certificate(geom, cfg):
    w, g = geom["width"], geom["hop"]
    T = cfg["times"][-1]
    u = [(w*w-j*j)**cfg["envelope_power"] for j in range(-w,w+1)]
    norm = sum(a*a for a in u)
    px = sum((a*j)**2 for a,j in zip(u,range(-w,w+1)))
    ext = [0,0]+u+[0,0]
    pv = g*g*sum((a-2*b+c)**2 for a,b,c in zip(ext,ext[1:],ext[2:]))
    def sqrt_up(n):
        scale = 10**10
        return Fraction(math.isqrt((n*scale**2)//norm)+1,scale)
    d = (sqrt_up(px)+T*sqrt_up(pv)+1)/(2*g)
    n=0
    while 2**n*d < T:
        n += 1
    # Normsum = (1.2+.6)/2 = .9. Natural logarithm of 2 < .7.
    # With reach >= 3*(2gT), the tail is <3*(11/12)**reach <=3*2**(-floor(reach/12)).
    reach=geom["half"]-w
    assert reach >= 3*(2*g*T) and reach//12 >= 29
    edge=Fraction(1,10**8)
    err=2*Fraction(9,10)*d*(1+Fraction(7,10)*n)+2*edge
    failure=min(Fraction(1),(err+d/(T-cfg["times"][-2])+edge)**2)
    def outward(x):
        return -(-x.numerator*10**7//x.denominator)/10**7
    return dict(isometry_error_upper=outward(err), double_write_failure_upper=outward(failure))


def schedule(cfg, electric, exchange, order):
    low, high = cfg["slow"], cfg["fast"]
    switch = [(low, low), (high, low) if order=="electric" else (low,high), (high, high)]
    u = I2.copy()
    for (a,b),time in zip(switch, np.diff(cfg["times"])):
        u = fixed(a*electric+b*exchange, time) @ u
    return u


def ideal_record(cfg, electric, exchange, order):
    u = schedule(cfg, electric, exchange, order)
    initial = I2[:,0]
    h = electric + exchange
    work = np.vdot(u@initial, cfg["fast"]*h@u@initial).real - cfg["slow"]*h[0,0]
    return dict(two_singlets_octet=abs(u[1,0])**2, matter_gain_two_singlets=work,
                matter_gain_unknown_extrema=np.linalg.eigvalsh(cfg["fast"]*u.conj().T@h@u-cfg["slow"]*h))


def finite(cfg, geom, j, u, electric, exchange, order):
    g = geom["hop"]
    half = geom["half"]
    x = np.arange(-half, half+1)
    rate = [np.where(x>=head,cfg["fast"],cfg["slow"]) for head in geom["heads"]]
    if order == "exchange":
        rate.reverse()
    low, high = cfg["slow"], cfg["fast"]
    middle = ((x>=geom["heads"][0]) & (x<geom["heads"][1]))
    right = x>=geom["heads"][1]
    lam = rate[0][:,None,None]*electric+rate[1][:,None,None]*exchange
    # At each x the first two columns carry both possible color inputs.
    # The third column advances the undisturbed cursor in the same box.
    start = np.zeros((len(x),2,3), dtype=complex)
    phase = (1j)**(j % 4)
    start[j+half,:,:2] = (u*phase)[:,None,None]*I2
    start[j+half,0,2] = u*phase
    max_potential = np.max(np.abs(np.linalg.eigvalsh(lam)))
    radius = 2*g+max_potential
    T = cfg["times"][-1]
    def apply_scaled(v):
        y = np.zeros_like(v)
        y[1:] -= g*v[:-1]
        y[:-1] -= g*v[1:]
        y[:,:,:2] += lam@v[:,:,:2]
        return y/radius
    # Fourier sample the Chebyshev coefficients. The rho=2 ellipse supplies a uniform tail.
    length = math.ceil(1.25*radius*T)+65
    count = 4*(length+1)
    theta = 2*math.pi*np.arange(count)/count
    coeff = np.fft.fft(np.exp(-1j*radius*T*np.cos(theta)))/count
    a = start
    b = apply_scaled(a)
    end = coeff[0]*a + 2*coeff[1]*b
    for n in range(2,length+1):
        a,b = b, 2*apply_scaled(b)-a
        end += 2*coeff[n]*b
    truncation = 8*math.exp(.75*radius*T-length*math.log(2))
    assert truncation < 1e-14
    # Both evolutions omit the same carrier constant 2g.
    iso = end[:,:,:2]
    cursor = end[:,0,2]
    ideal = schedule(cfg,electric,exchange,order)
    difference = iso - cursor[:,None,None]*ideal
    err = np.linalg.norm(difference.reshape(-1,2), 2)
    v = iso.reshape(-1,2)
    assert np.linalg.norm(v.conj().T@v-I2) < 1e-10 and abs(np.linalg.norm(cursor)-1)<1e-11
    def effect(mask):
        m = iso[mask].reshape(-1,2)
        return m.conj().T@m
    miss = np.linalg.eigvalsh(effect(~right))[-1]
    jrows = iso.reshape(len(x),4)/math.sqrt(2)
    choi = jrows.T@jrows.conj()
    # Direct independent checks of work in the cursor's dressed hop and the physical load.
    gain = sum(np.vdot(z, h @ z).real for z,h in zip(iso[:,:,0],lam)) - low*(electric+exchange)[0,0]
    psi = iso[:,:,0]
    dk = -2*g*np.vdot(psi[:-1],psi[1:]).real
    assert abs(dk+gain)<5e-10 and err<=geom["isometry_error_bound"]+1e-10
    return dict(order=order, worst_isometry_error=err, worst_failure_to_write_both=miss,
                free_wrong_side=np.sum(abs(cursor[~right])**2),
                middle_for_two_singlets=np.sum(abs(psi[middle])**2),
                octet_for_two_singlets=np.sum(abs(psi[:,1])**2), kinetic_change=dk,
                matter_gain_two_singlets=gain, choi_purity=np.trace(choi@choi).real,
                chebyshev_uniform_tail=truncation)


def calc():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    base = json.loads((HERE/cfg["physical_color"]).read_bytes())
    prior = json.loads((HERE/cfg["work_track"]).read_bytes())
    assert prior["intermediate_sites"] == 2 and cfg["carrier_momentum_over_pi"] == .5
    e = base["electric_energy_per_casimir"]*np.diag([0.,3.])
    p = base["exchange_energy"]*np.array([[1.,math.sqrt(8)],[math.sqrt(8),-1.]])/3
    normsum = (cfg["fast"]-cfg["slow"])*(np.linalg.norm(e,2)+np.linalg.norm(p,2))
    cases = []
    T = cfg["times"][-1]
    for g in cfg["finite_propagation_hops"]+cfg["analytic_hops"]:
        geom, j, u = structure(cfg,g)
        d = geom["smear_time"]
        geom["isometry_error_bound"] = 2*normsum*d*(1+max(0.,math.log(T/d)))+2*geom["edge_bound_one_evolution"]
        tail = geom["free_final_wrong_side_sqrt_bound"] + geom["edge_bound_one_evolution"]
        geom["failure_bound"] = min(1.,(geom["isometry_error_bound"]+tail)**2)
        geom["rational_certificate"] = rational_certificate(geom,cfg)
        if g in cfg["finite_propagation_hops"]:
            geom["finite"] = [finite(cfg,geom,j,u,e,p,order) for order in ["electric","exchange"]]
        cases.append(geom)
    return dict(ideal={o: ideal_record(cfg,e,p,o) for o in ["electric","exchange"]}, cases=cases)


def clean(a):
    if isinstance(a, dict):
        return {k:clean(v) for k,v in a.items()}
    if isinstance(a,(list,np.ndarray)):
        return [clean(v) for v in a]
    if isinstance(a,str):
        return a
    return float(a)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calc())
    path=HERE/"results.json"
    if args.check:
        if not close(result,json.loads(path.read_bytes())):
            raise SystemExit("3484 results mismatch")
        print("3484 check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
