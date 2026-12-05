"""Retain the microscopic thermal histories of three receivers and compute both joint tables."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def thermal_histories(p, low, high, beta):
    weights = np.exp(-beta*np.array([0,low,low+high]))
    weights /= weights.sum()
    excited = 1/(1+math.exp(beta*high))
    histories = []
    for level, a, b in itertools.product(range(3), range(2), range(2)):
        prob = weights[level]*(p if a else 1-p)*(excited if b else 1-excited)
        # Exchanges conserve level energy at each contact.
        mid = a if level < 2 else 2
        change = int(mid == 2 and b == 0) - int(mid == 1 and b == 1)
        histories.append((change,prob))
    assert math.isclose(sum(m for _,m in histories),1)
    return histories


def evaluate(p, visibility, low, high, beta, exponents):
    histories=thermal_histories(p,low,high,beta)
    tables = np.zeros((2,3,2))
    moments = np.zeros(2)
    for (a,pa),(b,pb),(c,pc) in itertools.product(histories,repeat=3):
        for fair in (-1,1):
            for route, other in enumerate((a,c)):
                sign = (1 if other>b else -1) if other!=b else fair
                prob = pa*pb*pc/2
                moments[route] += prob*sign
                tables[route,a+1] += prob*np.array([1-sign*visibility,1+sign*visibility])/2
    assert np.allclose(moments,0,atol=1e-14)
    assert np.allclose(tables[0].sum(axis=1),tables[1].sum(axis=1))
    assert np.allclose(tables.sum(axis=1),.5)
    y=np.array([-1,0,1])
    info=[]
    cov=[]
    for table in tables:
        independent=np.outer(table.sum(axis=1),table.sum(axis=0))
        info.append(float((table*np.log(table/independent)).sum()))
        cov.append(float(high*y @ table @ np.array([-1,1])))
    weights = tables[0].sum(axis=1)
    sign_mean = (tables[0,:,1]-tables[0,:,0])/(weights*visibility)
    saved = [float(weights @ np.log1p(sign_mean**2*math.tanh(b/2))) for b in exponents]
    assert abs(info[1]) < 2e-14
    info[1] = 0.0  # Independence gives zero exactly.
    return {"average_group_S2_decrease_interval": saved,
            "probabilities_of_high_heat_loss_idle_gain":weights.tolist(),
            "mean_signed_heat":float(high*y@tables[0].sum(axis=1)),
            "joint_route_real_A":tables[0].tolist(),"joint_route_independent_C":tables[1].tolist(),
            "heat_meter_covariance_by_route":cov, "mutual_information_nats":info}


def calculate():
    cargo=read("../../archive_2787_2802/2787/inputs.json")
    high=read("../../archive_2777_2786/2783/inputs.json")["rest_gap"]
    region=read("../2886/inputs.json")
    meter=read("../2886/independent_results.json")
    lam=read("../2882/inputs.json")["early_strength"]
    phase=lam*region["probe_strength"]*meter["probe_overlap"]/2
    idle=meter["idle_on_visibility"][0]
    visibility=idle*math.sin(phase)
    low=cargo["low_gap"]
    beta=-math.log(cargo["low_reference_ratio"])/low
    return {name:evaluate(cargo["preparations"][name],visibility,low,high,beta,meter["joint_exponent_interval"])
            for name in ("matched","positive_temperature_hot")}


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            verify(x[k],y[k])
    else:
        assert np.allclose(x,y,rtol=4e-11,atol=1e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate()
    if parser.parse_args().check:
        verify(data,read("independent_results.json"))
    else:
        (HERE/"independent_results.json").write_text(json.dumps(data,indent=2)+"\n","utf8")
    print("2888 independent thermal histories and conditional signal tables passed")

