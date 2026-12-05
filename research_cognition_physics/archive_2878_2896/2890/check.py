"""Two-slot tests with adaptive controls on a causal free field and its locally driven grid."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
HISTORIES = np.array(list(itertools.product((-1,1),repeat=2)))


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def term_data(a, size, w, nmax):
    y = np.minimum(np.arange(size),size-np.arange(size))*a
    x = y/w
    f = (np.maximum(2-x,0)**3 - 4*np.maximum(1-x,0)**3)/6
    f /= np.linalg.norm(f)
    n = np.arange(size//2+1)
    pl = abs(np.fft.rfft(f))**2/size
    pl[1:-1] *= 2
    kl = 2*np.pi*n/(size*a)
    ol = np.sqrt(1+(2*np.sin(a*kl/2)/a)**2)
    n = np.arange(nmax+1)
    norm = (151/315)*size*a/w
    pc = 2*np.sinc(n*w/(size*a))**8/norm
    pc[0] /= 2
    kc = 2*np.pi*n/(size*a)
    oc = np.sqrt(1+kc**2)
    tail = 2*(size*a/(np.pi*w))**8/(7*norm*nmax**7)
    assert abs(1-pc.sum()) < tail+3e-15
    return (kc,oc,pc),(kl,ol,pl),f,y,tail


def tail_local(f, y, a, w, extra, duration, nmax):
    outside = y > 2*w+extra*a
    om_max = math.sqrt(1+4/a**2)
    x = duration*om_max
    d_power = f.copy()
    u_tail, p_tail = 0.0, 0.0
    for n in range(nmax+1):
        norm = np.linalg.norm(d_power[outside])
        u_tail += norm*duration**(2*n)/math.factorial(2*n)
        p_tail += norm*duration**(2*n+1)/math.factorial(2*n+1)
        d_power = d_power+(2*d_power-np.roll(d_power,1)-np.roll(d_power,-1))/a**2
    u_tail += x**(2*nmax+2)/math.factorial(2*nmax+2)
    p_tail += duration*x**(2*nmax+2)/math.factorial(2*nmax+3)
    # Keep independent numerical padding; f lives in the transverse zero sector.
    eps = (u_tail + math.sqrt(om_max)*p_tail)/math.sqrt(2) + 1e-13
    covariance_pad = math.sqrt(2)*eps+eps*eps
    return dict(profile_q_tail=u_tail,profile_p_tail=p_tail,one_particle_tail=eps,
                gram_moment_pad=covariance_pad)


def moments(table, d, t):
    k, om, p = table
    spatial = np.cos(k*d)
    v = float(sum(p/(2*om)))
    cross = sum(p*spatial*np.exp(1j*om*t)/(2*om))
    return (v,float(cross.real),float(2*cross.imag))


def gram(data):
    v, sym, comm = data
    a, b = HISTORIES.T
    da, db = a[:,None]-a, b[:,None]-b
    logmag = -((da**2+db**2)*v+2*da*db*sym)/8
    phase = (a[:,None]+a)*db*comm/8
    return np.exp(logmag+1j*phase)


def moment_entry_pad(v, sym, comm):
    a, b = HISTORIES.T
    da, db = a[:, None]-a, b[:, None]-b
    return ((da**2+db**2)*v+2*abs(da*db)*sym+abs((a[:,None]+a)*db)*comm)/8


def matrix_bound(m):
    return float(np.linalg.eigvalsh(m)[-1])/2


def evaluate():
    cfg = read("inputs.json")
    op = read(cfg["source"])
    ngrid = read(cfg["cells"])["sites"][1]
    a = read(cfg["grid"])["initial_spacing_times_mass"]
    assert op["early_strength"] == op["late_strength"] == 1
    delta = op["pulse_width"]
    widths = {}
    cases = []
    for case in cfg["cases"]:
        w,d,t = case["w"],case["d"],case["T"]
        if w not in widths:
            cont,grid,f,y,tail = term_data(a,ngrid,w,cfg["continuum_positive_cut"])
            local = tail_local(f,y,a,w,cfg["local_padding_cells"],delta,cfg["taylor_power"])
            widths[w] = cont,grid,tail,local
        cont,grid,tail,local = widths[w]
        cc,ll = moments(cont,d,t),moments(grid,d,t)
        gc,gl = gram(cc),gram(ll)
        assert min(np.linalg.eigvalsh(gc)) > -1e-12
        assert min(np.linalg.eigvalsh(gl)) > -1e-12
        assert np.max(abs(np.diag(gc)-1)) < 1e-15
        local_delta = local["gram_moment_pad"]
        cov_err = local_delta+tail/2+2e-12
        pads = moment_entry_pad(cov_err, cov_err, 2*cov_err)
        diff = abs(gc-gl)
        lower = np.maximum(0,diff-pads)/2
        first, second = np.unravel_index(np.argmax(lower),lower.shape)
        upper = matrix_bound(diff+pads)+2e-13
        cases.append(dict(w=w,d=d,T=t,ideal_continuum_moments_V_C_c=cc,
                  ideal_grid_moments_V_C_c=ll,full_strategy_distance_upper=upper,
                  coherent_history_witness_lower=float(lower[first,second]),
                  witness_histories=[HISTORIES[first].tolist(),HISTORIES[second].tolist()],
                  common_outer_support_spacelike=(t+2*delta < d-4*w-2*a)))
    uniform = {}
    for w,(cont,grid,tail,local) in widths.items():
        _,oc,pc = cont
        _,ol,pl = grid
        first = pc[:len(pl)].copy()
        first[-1] *= 0.5
        missing = max(0.0,1-float(sum(first)))
        variation = missing+float(sum(abs(first-pl)))+3e-14
        dispersion = float(sum(first*abs(oc[:len(pl)]-ol)))+3e-14
        vmax = .5*(variation+dispersion)
        cross = .5*(variation+(cfg["uniform_max_time"]+1)*dispersion)
        du = local["gram_moment_pad"]+2e-12
        upper = matrix_bound(moment_entry_pad(vmax+du,cross+du,2*(cross+du)))+2e-13
        # Independent physical hardware errors on either realization, both contacts.
        ads = 4*cfg["per_contact_additional_channel_error"]
        uniform[str(w)] = dict(local_profile=local, continuum_mass_tail=tail,
               spectral_weight_distance=variation, mean_dispersion_difference=dispersion,
               uniform_full_strategy_distance_upper=upper,
               complete_with_qualified_hardware_upper=upper+ads)
    assert uniform["8"]["complete_with_qualified_hardware_upper"] < cfg["gross_strategy_tolerance"]
    return dict(hardware_contract_per_contact=cfg["per_contact_additional_channel_error"],
                cases=cases,uniform_all_grid_shifts_and_times=uniform)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        for xx,yy in zip(x,y,strict=True): compare(xx,yy)
    else:
        assert np.allclose(x,y,rtol=2e-10,atol=3e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=evaluate()
    if parser.parse_args().check:
        compare(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2890 local-pulse history Gram matrices and adaptive-strategy bounds passed")
