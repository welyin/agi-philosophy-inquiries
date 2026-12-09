"""Real-space bond and flux wiring, signed pole weights, and open-path partner experiment."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def curl(u):
    b = np.zeros_like(u)
    for i in range(3):
        j,k = (i+1)%3,(i+2)%3
        b[...,i] = np.roll(u[...,k],-1,j)-u[...,k] - np.roll(u[...,j],-1,k)+u[...,j]
    return b


def curl_adjoint(b):
    u = np.zeros_like(b)
    for i in range(3):
        j,k = (i+1)%3,(i+2)%3
        u[...,k] += np.roll(b[...,i],1,j)-b[...,i]
        u[...,j] -= np.roll(b[...,i],1,k)-b[...,i]
    return u


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old = json.loads((HERE/cfg["channels"]).read_text(encoding="utf8"))
    thermal = json.loads((HERE/cfg["thermal_receiver"]).read_text(encoding="utf8"))
    L = 6
    xyz = np.indices((L,L,L))
    names = ["R","A","B"]
    axes = cfg["rail_axes_in_R_A_B_order"]
    sign = []
    waves = []
    for name,axis in zip(names,axes):
        m = old["modes"][name]
        parity = np.sum(xyz*np.array(m)[:,None,None,None],axis=0)//3
        pattern = (-1.)**parity
        sign.append(pattern)
        wave = np.zeros((L,L,L,3))
        wave[...,axis] = pattern/math.sqrt(L**3)
        waves.append(wave)
    edges = cfg["edge_order"]
    for i,j in edges:
        a,b = axes[i],axes[j]
        normal = 3-a-b
        chi = sign[i]*sign[j]
        for sigma in (-1,1):
            for n,wave in enumerate(waves):
                ep = np.zeros_like(wave)
                delta = wave[...,a]-sigma*chi*wave[...,b]
                ep[...,a] = delta
                ep[...,b] = -sigma*chi*delta
                qflux = curl(wave)
                field = np.zeros_like(wave)
                field[...,normal] = (1+sigma*chi)*qflux[...,normal]/4
                eq = curl_adjoint(field)
                target = (int(n==i)-sigma*int(n==j))*(waves[i]-sigma*waves[j])
                np.testing.assert_allclose(ep,target,atol=1e-15,rtol=0)
                np.testing.assert_allclose(eq,target,atol=1e-15,rtol=0)
    # Translation by one y-cell gauge-conjugates two static devices, on all original bonds.
    winding = [sign[i]*sign[j] for i,j in edges]
    factors = [1,-1,-1]
    for f,w in zip(factors,winding):
        assert np.array_equal(np.roll(w,1,axis=1),f*w)
    g_hz = cfg["link_frequency_Hz"]
    t1 = old["common_population_lifetime_s"]
    pulses = [theta/(2*g_hz) for theta in cfg["angles_pi_units"]]
    p = math.exp(-sum(pulses)/t1)
    rows = []
    for signs in itertools.product((-1,1),repeat=3):
        Ks = []
        for (i,j),ss in zip(edges,signs):
            d = np.eye(3)[i]-ss*np.eye(3)[j]
            Ks.append(np.outer(d,d))
        vals,V = np.linalg.eigh(sum(Ks))
        groups = {}
        for ev,wt in zip(vals,np.abs(V[0,:])**2):
            label = int(round(ev))
            groups[label] = groups.get(label,0.)+wt
        prod = math.prod(signs)
        target = {0:1/3,3:2/3} if prod==1 else {1:2/3,4:1/3}
        for key,wt in target.items():
            assert abs(groups[key]-wt)<1e-14
        psi = np.array([1.,0.,0.],complex)
        for K,t in zip(Ks,pulses):
            ev,V = np.linalg.eigh(K)
            psi = (V*np.exp(-2j*np.pi*g_hz*t*ev)) @ V.T @ psi
        out = 2 if prod==1 else 0
        assert abs(abs(psi[out])-1)<1e-14
        if prod==1:
            assert abs(psi[2]-signs[2])<1e-14
        rows.append({"edge_signs":list(signs),"loop_product":prod,"pole_weights_R":target,
                     "B_count_all_trials":round(p*abs(psi[2])**2,14),
                     "R_count_all_trials":round(p*abs(psi[0])**2,14),
                     "W_to_independent_lossless_D":round(math.sqrt(p)*psi[2].real,14)})
    nu = max(row["thermal_B_mean_excitations"] for row in thermal["thermal_supply"])
    area = cfg["allowed_relative_pulse_area_error"]
    drift = 2*(1+nu)*sum(cfg["angles_pi_units"])*math.pi*area
    p_min = math.exp(-sum(pulses)*(1+area)/t1)
    return {"spatial_cells_checked":L**3,"real_links":3*L**3,
            "hot_all_trial_read_error_from_angle":drift,
            "lower_abs_signed_read_with_frozen_errors":p_min-drift-cfg["all_start_readout_halfwidth"],
            "edge_pulses_s":pulses,"survival_all_three_pulses":p,"rows":rows}


def check(a,b):
    if isinstance(a,dict):
        a = {str(k):v for k,v in a.items()}
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b): check(u,v)
    else:
        np.testing.assert_allclose(a,b,atol=3e-14,rtol=5e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    arg=ap.parse_args()
    result=calculate()
    if arg.check:
        check(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3697 full wiring closure, loop-port weights and unknown-partner ambiguity verified")
    else:
        print(json.dumps(result,indent=2))
