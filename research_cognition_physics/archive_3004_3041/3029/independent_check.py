"""Closed strain cycle on two hybrid charge bands: work, conversion noise, records."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
V = np.array([1., .65])
U = np.array([1., .8*math.sqrt(.65)])
L, AMP, CYCLES, BETA = 12., .03, 18, 2.
STEPS = 65536


def material(n):
    if n == 0:  # fixed neutral zero momentum, positive charge harmonic mode
        return np.array([np.linalg.norm(U)]), np.zeros((1,1)), np.array([np.linalg.norm(U)])
    d = np.diag((2*np.pi*n*V/L)**2)
    w2, o = np.linalg.eigh(d+np.outer(U,U))
    return np.sqrt(w2), o.T@d@o, o.T@U


def propagate(w,d,u,drive,steps):
    """Exact frozen-slice propagators, plus an analytic error for the smooth sine."""
    period = 2*np.pi/drive
    dt = period/steps
    s = AMP*np.sin(2*np.pi*(np.arange(steps)+.5)/steps)
    op = np.exp(-2*s)[:,None,None]*d + np.outer(u,u)
    vals, vecs = np.linalg.eigh(op)
    freq = np.sqrt(vals)
    vt = np.swapaxes(vecs,-1,-2)
    cs = (vecs*np.cos(freq*dt)[:,None,:])@vt
    ss = np.sin(freq*dt)
    qp = (vecs*(ss/freq)[:,None,:])@vt
    pq = (vecs*(ss*freq)[:,None,:])@vt
    scale = np.sqrt(w)
    up = np.exp(-s)[:,None,None]*qp*np.outer(scale,scale)
    down = -np.exp(s)[:,None,None]*pq/np.outer(scale,scale)
    slices = np.concatenate([np.concatenate([cs*scale[:,None]/scale[None,:],up],axis=2),
                             np.concatenate([down,cs*scale[None,:]/scale[:,None]],axis=2)],axis=1)
    while len(slices) > 1:
        slices = slices[1::2]@slices[::2]
    one = slices[0]
    endpoint = np.linalg.matrix_power(one,CYCLES)
    oscillator_norm = float(np.linalg.norm(np.outer(u/scale,u/scale),2))
    max_period_start = max(np.linalg.norm(np.linalg.matrix_power(one,j),2)
                           for j in range(CYCLES+1))
    path_norm = max_period_start*math.exp(oscillator_norm*period*math.sinh(AMP))
    slope = math.exp(AMP)*max(w)+2*math.cosh(AMP)*oscillator_norm
    integral_error = CYCLES*period*AMP*drive*dt*slope/4
    s_error = np.linalg.norm(endpoint,2)*math.expm1(path_norm**2*integral_error)
    wd = np.diag(np.tile(w,2))
    g = endpoint.T@wd@endpoint-wd
    g_error = max(w)*s_error*(2*np.linalg.norm(endpoint,2)+s_error)
    return g,g_error,s_error


def mean(g,occ):
    return float(np.dot(np.diag(g),np.tile(occ+.5,2))/2)


def fock_work(g,err):
    # The quadratic work operator visits at most level 3 on these initial states.
    a = np.diag(np.sqrt(np.arange(1,5)),1)
    q,p = (a+a.T)/math.sqrt(2), (a-a.T)/(1j*math.sqrt(2))
    one = np.eye(5)
    ops = [np.kron(q,one),np.kron(one,q),np.kron(p,one),np.kron(one,p)]
    factors = [(op@other+other@op)/2 for op in ops for other in ops]
    records = {}
    for first,second in ((0,0),(0,1),(1,0),(1,1)):
        columns = np.array([op[:,5*first+second] for op in factors]).T
        out = columns@g.flatten()/2
        value = out[5*first+second].real
        square = np.vdot(out,out).real
        # ||delta G||_F <= 2||delta G||_2 for a four-dimensional phase space.
        dvec = np.linalg.norm(columns,2)*err
        records[(first,second)] = (value,square,dvec*(2*math.sqrt(square)+dvec))
    return records


def calculate():
    w,_,u = material(1)
    drive = float(w[1]-w[0])
    mode_sq = u*u/(2*w)
    matrix_sq = float(4*np.prod(mode_sq))
    occupancy = 1/np.expm1(BETA*w)
    up = matrix_sq*occupancy[0]*(1+occupancy[1])
    down = matrix_sq*occupancy[1]*(1+occupancy[0])
    assert abs(down/up-math.exp(-BETA*drive)) < 1e-12
    work,work_error,var_cap = {},{},{}
    moments = {}
    checks = {}
    for n in range(4):
        wf,d,uf = material(n)
        g,err,ds = propagate(wf,d,uf,drive,STEPS)
        gc,_,_ = propagate(wf,d,uf,drive,STEPS//4)
        copies = 1 if n==0 else 2
        checks[str(n)] = {"operator_G_error_bound":err,
                          "phase_space_propagator_error_bound":ds,
                          "coarsened_measured_G_change":np.linalg.norm(gc-g,2)}
        zero = np.zeros_like(wf)
        loads = {"vacuum":zero,"true_thermal":1/np.expm1(BETA*wf),
                 "upper_loaded":zero.copy(),"lower_loaded_same_energy":zero.copy(),
                 "both_marginals_half":zero.copy()}
        if n==1:
            loads["upper_loaded"][1] = 1.
            loads["lower_loaded_same_energy"][0] = wf[1]/wf[0]
            loads["both_marginals_half"][:] = .5
            moments = fock_work(g,err)
        for name,ns in loads.items():
            work[name] = work.get(name,0.)+copies*mean(g,ns)
            work_error[name] = work_error.get(name,0.)+copies*err*sum(ns+.5)
            if name != "both_marginals_half":
                cap = (np.linalg.norm(g,2)+err)**2*(np.sum((ns+.5)**2)+len(wf)/4)
                var_cap[name] = var_cap.get(name,0.)+copies*cap
    # Both mixtures have identical covariance, so total mean squared cancels.
    # Other harmonics are identically prepared and the cosine/sine inputs independent.
    m2 = 2*(moments[0,0][1]+moments[1,1][1]-moments[0,1][1]-moments[1,0][1])/2
    margin = sum(m[2] for m in moments.values())
    assert m2-margin>0 and work["upper_loaded"]+work_error["upper_loaded"]<0
    assert work["lower_loaded_same_energy"]-work_error["lower_loaded_same_energy"]>0
    shots,stat_width = 2000000, .015
    fail = sum(var_cap[key] for key in ["true_thermal","upper_loaded",
                                        "lower_loaded_same_energy"])/(shots*stat_width**2)
    assert fail < .01
    return {"scope":"Synthetic finite band n=0, +/-1,+/-2,+/-3 in a prescribed closed strain cycle",
            "strain":{"amplitude":AMP,"drive_frequency":drive,"cycles":CYCLES,
                      "time":CYCLES*2*np.pi/drive,"frozen_steps_per_period":STEPS},
            "mode1":{"low_high":w,"vacuum_electric_weights":mode_sq,
                     "difference_frequency_matrix_squared":matrix_sq,"beta":BETA,
                     "thermal_absorption_emission_weights_one_real_mode":[up,down],
                     "thermal_emission_to_absorption":down/up,
                     "correlated_and_anticorrelated_single_side_weights":[matrix_sq,matrix_sq/2]},
            "whole_seven_real_sectors_mean_drive_work":work,
            "mean_work_absolute_numerical_bounds":work_error,
            "thermal_TPM_mean_work_sampling":{
                 "individual_single_shot_variance_upper_bounds":var_cap,
                 "independent_shots_per_load":shots,"absolute_statistical_width":stat_width,
                 "three_load_failure_bound":fail},
            "TPM_variance_correlated_minus_anticorrelated_full_band":m2,
            "absolute_numerical_bound_on_variance_difference":margin,
            "independent_mesh_check_and_error_bounds":checks}


def stable(obj):
    if isinstance(obj,np.ndarray):
        return stable(obj.tolist())
    if isinstance(obj,(float,np.floating)):
        return round(float(obj),10)
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items()}
    return obj


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--write",action="store_true")
    modes.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=stable(calculate())
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    elif json.loads(target.read_text(encoding="utf-8"))!=result:
        raise SystemExit("Stored 3029 independent values differ")
    else:
        print("3029 independent finite-strain work and noise check OK")
