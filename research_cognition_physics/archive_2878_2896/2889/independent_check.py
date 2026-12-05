"""Cylinder Fourier sums for a moving real probe and a positive, very small image difference."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def direct(velocity, period, width, separation, times, cut):
    gamma = 1/math.sqrt(1-velocity**2)
    n = np.arange(-cut, cut+1)
    k = 2*np.pi*n/period
    omega = np.hypot(1, k)
    boosted_omega = gamma*(omega-velocity*k)
    boosted_k = gamma*(k-velocity*omega)
    norm = (151/315)*period/width
    weight = np.sinc(boosted_k*width/(2*np.pi))**8/norm
    v = float(np.sum(weight/(2*omega)))
    generator_charge = float(np.dot(weight,boosted_omega/omega))
    lab_e, lab_p = float(sum(weight)/8), float(np.dot(weight,k/omega)/8)
    kmin = 2*np.pi*cut/period
    decay = gamma*(1-abs(velocity)*math.sqrt(1+1/kmin**2))
    tail = 2*(period/(np.pi*width*decay))**8/(norm*7*cut**7)
    assert abs(lab_e-gamma/8) < tail/8+1e-12
    assert abs(lab_p-gamma*velocity/8) < tail/8+1e-12
    assert abs(generator_charge-1) < gamma*(1+abs(velocity))*tail+1e-12
    rows = {}
    for t in times:
        phase = boosted_omega*t-boosted_k*separation
        symmetric = float(np.sum(weight*np.cos(phase)/(2*omega)))
        comm = float(np.sum(weight*np.sin(phase)/omega))
        ds = float(-np.sum(weight*(boosted_omega/omega)*np.sin(phase))/2)
        dc = float(np.sum(weight*(boosted_omega/omega)*np.cos(phase)))
        rows[str(t)] = dict(covariance=symmetric, commutator_over_i=comm,
                           YY=math.exp(-v)*math.sinh(symmetric),
                           late_X_difference=-2*math.exp(-v/2)*math.sin(comm/4)**2,
                           dYY_dproper_time=math.exp(-v)*math.cosh(symmetric)*ds,
                           dlate_X_difference_dproper_time=-.5*math.exp(-v/2)*math.sin(comm/2)*dc,
                           lab_center_time=gamma*(t+velocity*separation),
                           lab_center_y=gamma*(separation+velocity*t))
    return dict(vacuum_variance=v, idle_visibility=math.exp(-v/2), tail_weight_upper=tail,
                rest_frame_derivative_charge=generator_charge,
                lab_energy_per_branch=lab_e, lab_y_momentum_per_branch=lab_p, times=rows)


def basis(order, x):
    if order == 1:
        return (np.abs(x)<.5).astype(float)
    result = ((x+order/2)*basis(order-1, x+.5)
              +(order/2-x)*basis(order-1, x-.5))/(order-1)
    return np.where(np.abs(x) < order/2, result, 0.)


def image_shift(order, period, width, gamma):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    rapidity = (nodes+1)*1.05
    c0 = 151/315
    result = 0.
    for lobe in range(4):
        u = width*(lobe+(nodes+1)/2)
        def paired(g):
            center = period**2+u**2
            side = 2*g*period*u
            zlo,zhi = np.sqrt(center-side),np.sqrt(center+side)
            return (np.exp(-zlo[:,None]*np.cosh(rapidity))
                    + np.exp(-zhi[:,None]*np.cosh(rapidity))) @ (1.05*weights)
        result += np.dot(weights*width/2*basis(8, u/width)/c0, paired(gamma)-paired(1))/np.pi
    return result


def calculate():
    src=read("../2882/inputs.json")
    period=read("../../archive_2854_2877/2857/inputs.json")["rectangles_in_inverse_higgs_mass"]["narrow"][1]
    velocity=.6
    gamma=1/math.sqrt(1-velocity**2)
    width=src["width"]
    cut=8192
    times = src["anchor_times"] + [src["anchor_times"][-1]/gamma]
    out={str(v): direct(v,period,width,src["y_shift"],times,cut)
         for v in (0.,velocity)}
    im1=image_shift(38, period, width, gamma)
    im2=image_shift(48, period, width, gamma)
    assert 0 < im1 and abs(im1/im2-1) < 1e-10
    # First image has a strict lower from u in [2,3] and K2>=K0.
    zmax=math.sqrt(period**2+9+6*gamma*period)
    c0=151/315
    positive_floor=(basis(8,np.array([3/width]))[0]/(2*np.pi*c0)
                    * (4*period)**2*(gamma**2-1)
                    * .05*math.exp(-zmax*math.cosh(.05))/(4*zmax**2))
    infinity_bound=lambda z: math.sqrt(np.pi/(2*z))*math.exp(-z)
    rem=(width/c0)/np.pi*infinity_bound(2*period-2*gamma*4*width)/(1-math.exp(-period))
    all_upper=(width/c0)/np.pi*infinity_bound(period-2*gamma*4*width)/(1-math.exp(-period))
    assert positive_floor<im2<all_upper and rem<1e-100
    return dict(direct=out, strictly_positive_variance_change_floor=float(positive_floor),
                first_image_variance_difference_quadrature=im2,
                remaining_image_upper=rem, rigorous_full_variance_difference_upper=all_upper)


def compare(left,right):
    if isinstance(left,dict):
        assert set(left)==set(right)
        for key,item in left.items(): compare(item,right[key])
    elif abs(left) < 1e-30 and abs(right) < 1e-30:
        assert math.isclose(left,right, rel_tol=2e-10, abs_tol=1e-150)
    else:
        assert math.isclose(left,right, rel_tol=3e-10, abs_tol=3e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    vals=calculate()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(vals,read(path))
    else:
        path.write_text(json.dumps(vals,indent=2)+"\n",encoding="utf8")
    print("2889 direct boosted spectrum, finite clocks and image convexity PASS")
