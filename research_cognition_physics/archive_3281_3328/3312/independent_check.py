"""Full Ward identity and independent invariant-mass integration for the three-body channel."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
INP = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
METRIC = np.diag([1.,-1.,-1.,-1.])
M = INP["mass"]
H = 2*M*math.sqrt(INP["lambda"])


def kinematics(energy, v, z):
    W = 3*M+energy
    pair = 2*M+v*energy
    qstar = .5*math.sqrt(v*energy*(4*M+v*energy))
    momentum = math.sqrt(energy*(1-v)*(W+M+pair)*(W-pair+M)*(W+pair-M))/(2*W)
    epair = math.hypot(pair,momentum)
    gamma, beta = epair/pair, momentum/epair
    p1 = [gamma*(pair/2+beta*qstar*z),qstar*math.sqrt(1-z*z),0.,-gamma*(qstar*z+beta*pair/2)]
    p2 = [gamma*(pair/2-beta*qstar*z),-p1[1],0.,-gamma*(-qstar*z+beta*pair/2)]
    p3 = [math.hypot(M,momentum),0.,0.,momentum]
    return np.array([p1,p2,p3]), qstar, momentum


def full_form_factor(p, xi):
    q = p.sum(axis=0)
    s = q@METRIC@q
    total = -METRIC.copy()
    coefficients = []
    for leg in p:
        internal = q-leg
        d = internal@METRIC@internal-M**2
        total += (np.outer(leg,internal)+np.outer(internal,leg)
                  -METRIC*(leg@METRIC@internal+M**2))/d
        coefficients.append(1/d)
    source = -sum(coefficients[:2])
    total += xi*(np.outer(q,q)-METRIC*s)*source
    return H*total


def boost_test():
    beta = np.array(INP["boost"])
    gamma = 1/math.sqrt(1-beta@beta)
    lorentz = np.eye(4)
    lorentz[0,0] = gamma
    lorentz[0,1:] = lorentz[1:,0] = gamma*beta
    lorentz[1:,1:] += np.outer(beta,beta)*(gamma-1)/(beta@beta)
    p = kinematics(.6,.31,.26)[0]
    boosted = p@lorentz.T
    q = boosted.sum(axis=0)
    res = []
    for xi in [0.,.25,2/3]:
        tensor = full_form_factor(boosted,xi)
        assert np.max(abs(lorentz@full_form_factor(p,xi)@lorentz.T-tensor)) < 1e-13
        res.append(float(np.max(abs(q@METRIC@tensor))/H))
        assert res[-1] < 1e-12
        assert np.allclose(q@METRIC@(tensor+H*METRIC), H*q)
    return max(res)


def integrate(energy, order):
    nodes, weights = leggauss(order)
    columns = np.zeros(4)
    for x, wx in zip(nodes,weights):
        angle = math.pi*(1+x)/2
        v = (1-math.cos(angle))/2
        dv = wx*math.pi*math.sin(angle)/4
        for z, wz in zip(nodes,weights):
            p, qstar, momentum = kinematics(energy,v,z)
            tensor = full_form_factor(p,0)
            improved = full_form_factor(p,2/3)
            spatial = tensor[1:,1:]
            stf = spatial-np.eye(3)*np.trace(spatial)/3
            S = np.sum(stf*stf)/5
            T = np.trace(METRIC@tensor)
            I = np.trace(METRIC@improved)
            s = (3*M+energy)**2
            inv = 1/(s-2*math.sqrt(s)*p[:,0])
            assert abs(T/H + 1 + (s+2*M*M)*sum(inv)) < 2e-13
            assert abs(I/H - T/H - 2*s*sum(inv[:2])) < 2e-13
            dphi = dv*wz/2*energy*momentum*qstar/(16*math.pi**3*(3*M+energy))
            columns += dphi*np.array([1.,S,T*T,I*I])
    phi, tt, tr, imp = columns
    return np.array([phi/energy**2, tt*M**2/(2*math.pi*H**2*energy**4),
                     tr/(2*math.pi*H**2*energy**2),
                     imp*M**2/(2*math.pi*H**2*energy**4), imp/tt])


def calculate():
    ward = boost_test()
    C = 1/(math.sqrt(3)*math.pi**3)
    limits = np.array([1/(192*math.sqrt(3)*math.pi**2), C/2592, 3*C/8, 13*C/864, 39.])
    rows = []
    for energy in INP["excess_energies"]:
        low, high = [integrate(energy,k) for k in INP["quadrature_orders"]]
        assert np.max(abs(low/high-1)) < 1e-9
        rows.append(high.tolist())
    assert np.max(abs(np.array(rows[0])/limits-1)) < .002
    eps = INP["excess_energies"][0]
    signs = []
    for v in INP["test_invariant_pair_fractions"]:
        p = kinematics(eps,v,0.)[0]
        trace = np.trace(METRIC@full_form_factor(p,2/3))
        signs.append({"pair_fraction":v,"scaled_signed_trace":trace*M/(H*eps),
                      "threshold_limit":8*v-8/3})
    assert signs[0]["scaled_signed_trace"] < 0 < signs[1]["scaled_signed_trace"]
    return {"ordered_columns":["Phi3/eps^2","rho_TT*m^2/(h^2 eps^4)","rho_trace/(h^2 eps^2)",
                               "rho_improved_trace*m^2/(h^2 eps^4)","rho_improved_trace/rho_TT"],
            "exact_threshold_limits":limits.tolist(),"rows_in_input_energy_order":rows,
            "xi_two_thirds_signed_trace_events":signs,"boosted_Ward_residual_over_h_below_1e_minus_12": ward<1e-12}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,(bool,str)):
        return x
    return float(f"{x:.8g}")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    report=rounded(calculate())
    path=HERE/"independent_results.json"
    if args.check:
        assert report==json.loads(path.read_text(encoding="utf-8"))
        print("3312 independent Ward, threshold and trace checks passed")
    else:
        path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
