"""Mechanical readout that conditionally swaps entanglement to two untouched partners."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def sectors(cfg):
    spec = importlib.util.spec_from_file_location("two_exchange_frames", HERE / cfg["exchange_builder"])
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    frames,hz,_,hk = b.setup(read(cfg["electrons"]))
    motion = read(cfg["mechanics"])
    q = motion["q0"]
    assert cfg["position_phase_slope"] == 0
    sampled = {}
    for sym,(h,same,lever,far) in frames.items():
        field = h + np.diag(cfg["onsite_over_V"]*same+cfg["far_gate_over_V"]*far)
        left, right = field-np.diag(q*lever),field+np.diag(q*lever)
        initial, basis = np.linalg.eigh(left)
        m = len(initial)
        result = {}
        for nu in cfg["tunnel_MHz"]:
            hop = -np.eye(m)*nu*1e6/(2*hz)
            levels,v = np.linalg.eigh(np.block([[left,hop],[hop,right]]))
            prepare = v[:m].conj().T@basis
            for t in cfg["times_ns"]:
                branches = v@(np.exp(-2j*np.pi*(levels-levels[0])*hz*1e-9*t)[:,None]*prepare)
                l,r = branches[:m],branches[m:]
                for temperature in (cfg["training_temperature_K"],cfg["holdout_temperature_K"]):
                    w=np.exp(-(initial-initial[0])*hk*hz/temperature)
                    w/=w.sum()
                    rho_lr = np.sum(l*r.conj()*w)
                    p_right = np.sum(abs(r)**2*w)
                    xyz=[2*rho_lr.real,-2*rho_lr.imag,1-2*p_right]
                    assert np.linalg.norm(xyz)<=1+1e-10
                    parking = np.sum((l.conj()*(left@l)+r.conj()*(left@r))*w).real
                    work=(parking-initial@w)*hz/1e6
                    result[(temperature,nu,t)] = (xyz,work)
        sampled[sym] = result
    return sampled


def tail(n,k,p):
    return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))


def classify(pa,pb,eps,n,k,cfg):
    a,b=tail(n,k,pa),tail(n,k,pb)
    al=tail(n,k,max(0.,pa-eps))
    bh=tail(n,k,min(1.,pb+eps))
    p=(a+3*b)/4
    f=a/(a+3*b) if p else 0
    return {"marked":p, "conditional_singlet":f, "unconditional_witness_margin":(a-3*b)/8,
            "sector_pass_singlet":a,"sector_pass_per_triplet":b,
            "low_unconditional_witness":(al-3*bh)/8-cfg["source_total_trace_distance_tolerance"],
            "low_singlet_for_ideal_Bell_sources":al/(al+3*bh) if al+3*bh else 0}


def compute(cfg):
    data=sectors(cfg)
    cold,hot=cfg["training_temperature_K"],cfg["holdout_temperature_K"]
    axes=cfg["support_pauli_axes"]
    table={}
    for key,(sr,sw) in data[1].items():
        tr,tw=data[-1][key]
        table["_".join(map(str,key))]={"singlet_Bloch":sr,"triplet_Bloch":tr,
                "singlet_round_work_over_h_MHz":sw,"triplet_round_work_over_h_MHz":tw}
    def rates(T,nu,t,axis,sgn):
        return [(1+sgn*data[s][(T,nu,t)][0][axes.index(axis)])/2 for s in (1,-1)]
    def epsilon(t):
        return cfg["conditional_probability_halfwidth"] + np.pi*t*cfg["extra_bias_MHz"]/1000
    best_by_axis = {}
    for family in ("XYZ","Z"):
        optima={}
        for n in cfg["allowed_repetitions"]:
            best = None
            for nu in cfg["tunnel_MHz"]:
                for t in cfg["times_ns"]:
                    for axis in family:
                        for sign in (-1,1):
                            pa,pb=rates(cold,nu,t,axis,sign)
                            for k in range(1,n+1):
                                low=classify(pa,pb,epsilon(t),n,k,cfg)["low_unconditional_witness"]
                                if best is None or low>best[0]:
                                    best=(low,nu,t,axis,sign,k)
            optima[str(n)] = list(best)
        best_by_axis[family] = optima
    crossing = [n for n in cfg["allowed_repetitions"] if best_by_axis["XYZ"][str(n)][0]>.01]
    assert crossing, "no registered protocol crosses the frozen threshold"
    n=min(crossing)
    _,nu,t,axis,sign,k=best_by_axis["XYZ"][str(n)]
    holdouts={}
    for T in [cold,hot]:
        pa,pb=rates(T,nu,t,axis,sign)
        row=classify(pa,pb,epsilon(t),n,k,cfg)
        sw,tw=(data[s][T,nu,t][1] for s in (1,-1))
        row.update({"single_rates":[pa,pb],"mean_source_work_per_initial_pair_over_h_MHz":
                        n*(sw+3*tw)/4, "isolated_time_ns":n*t,
                    "same_axis_partner_correlation":(1-4*row["conditional_singlet"])/3,
                    "remote_state_PPT_negativity":max(0.,row["conditional_singlet"]-.5)})
        holdouts[str(T)]=row
    # All unheralded starts contribute zero to the remote witness; heralds contribute -1 or +1/2.
    failure=.01
    witness_shots=math.ceil(1.5**2*math.log(2/failure)/(2*.006**2))
    distinct_training_means=len(cfg["tunnel_MHz"])*len(cfg["times_ns"])*len(axes)*2
    shots_per_training=math.ceil(math.log(2*distinct_training_means/failure)/(2*.004**2))
    return {"empirical_design":{"remote_initial_pairs":witness_shots,"remote_stat_error":.006,
                               "remote_systematic_allowance":.0005,"training_means":distinct_training_means,
                               "calibration_trials_each":shots_per_training,"training_stat_error":.004,
                               "training_readout_systematic":.001,"each_campaign_failure_limit":failure},
            "setting":{"repetitions":n,"nu_MHz":nu,"time_ns":t,"axis":axis,"sign":sign,"min_count":k},
            "data":table,"cold_design_by_axes":best_by_axis,"fixed_protocol":holdouts}


def agrees(x,y):
    if isinstance(x,dict):
        return x.keys() == y.keys() and all(agrees(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(agrees(a,b) for a,b in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,abs_tol=1e-8,rel_tol=2e-6)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    cfg=read("inputs.json")
    result=compute(cfg)
    if args.check:
        assert agrees(result,read("results.json"))
        print("3800 mechanical effects, fixed remote Bell witness and energy costs reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
