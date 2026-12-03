"""Finite sector-resolved mechanical holdout on the same two-vertex color link."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from math import comb
from pathlib import Path


HERE = Path(__file__).resolve().parent


def weighted_force_counts(ports, sectors, shell):
    rows = defaultdict(int)
    for a in (0,1):
        for b in product((0,1),repeat=ports-1):
            occupied = sum(b)
            n = a+occupied
            scalar_multiplicity = (1,1,2)[occupied]
            rows["vacuum",0] += scalar_multiplicity*shell(n)
            if a:
                for m,copies in sectors.items():
                    octets = (0,1,4)[occupied]
                    rows["octet",m] += octets*copies*shell(n+m)
    return dict(rows)


def mechanics(counts, sign, cfg, preload):
    tau, v = F(cfg["pulse_time"]), F(cfg["blind_speed"])
    mass = F(cfg["mass_each"])
    mu = mass/2
    forces = cfg["slope_by_octet_energy"]
    law = defaultdict(F)
    for (sector,m),count in counts.items():
        if not count:
            continue
        f = sign*F(forces[str(m)]) if sector=="octet" else F(0)
        kick = f*tau
        v0 = preload*v
        before = (-mass*v0/2, mass*v0/2)
        after = (before[0]-kick,before[1]+kick)
        work = v0*kick + kick**2/(2*mu)
        displacement = v0*tau+f*tau**2/(2*mu)
        assert after[0]+after[1] == before[0]+before[1]
        assert work == f*displacement == sum(p*p/(2*mass) for p in after)-sum(p*p/(2*mass) for p in before)
        law[-kick,kick,work] += F(count,sum(counts.values()))
    return dict(law)


def moment(law, col):
    return sum(event[col]*prob for event,prob in law.items())


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old=json.loads((HERE/cfg["old_source"]).read_text(encoding="utf-8"))
    old_result=json.loads((HERE/cfg["old_result"]).read_text(encoding="utf-8"))
    n,E=old["reservoir_sites"],old["total_quanta"]
    sectors={int(k):v for k,v in old["flux_multiplicities"][cfg["spectrum"]].items()}
    shells=lambda taken: comb(n,E-taken) if 0<=E-taken<=n else 0
    four,six=[weighted_force_counts(ports,sectors,shells) for ports in (2,3)]
    reference=old_result["models"][cfg["spectrum"]]
    assert [sum(four.values()),sum(six.values())] == [reference["four_total"],reference["six_total"]]
    total_octets=sum(four["octet",m] for m in sectors)
    cond={m:F(four["octet",m],total_octets) for m in sectors}
    force={m:F(cfg["slope_by_octet_energy"][str(m)]) for m in sectors}
    r={m:F(shells(3+m),shells(2+m)) for m in sectors}
    mean_f=sum(cond[m]*force[m] for m in sectors)
    mean_rf=sum(cond[m]*r[m]*force[m] for m in sectors)
    mean_f6=F(total_octets,sum(six.values()))*(2*mean_f+4*mean_rf)
    assert mean_f==0 and mean_f6 == F(255,9523)
    v,tau=F(cfg["blind_speed"]),F(cfg["pulse_time"])
    six_mechanical={}
    for mirror in (1,-1):
        w_minus,w_plus=[mechanics(six,mirror,cfg,s) for s in (-1,1)]
        kick=moment(w_plus,1)
        work_diff=moment(w_plus,2)-moment(w_minus,2)
        assert work_diff==2*v*kick and kick==mirror*tau*mean_f6
        six_mechanical[str(mirror)]={"right_mean_impulse":str(kick),
          "work_at_minus_speed":str(moment(w_minus,2)),"work_at_plus_speed":str(moment(w_plus,2)),
          "mean_work_difference":str(work_diff),"mean_even_work":str((moment(w_plus,2)+moment(w_minus,2))/2)}
    for s in (-1,1):
        assert mechanics(four,1,cfg,s)==mechanics(four,-1,cfg,s)
    failure=F(cfg["max_transfer_failure_probability"])
    fmax=max(map(abs,force.values()))
    source_bias=2*failure*fmax*tau
    impulse_error=F(cfg["max_differential_impulse_error"])+source_bias
    mu=F(cfg["mass_each"])/2
    work_error=(2*F(cfg["max_error_in_each_work_mean"])+2*tau*fmax*F(cfg["max_speed_preparation_bias"])
                +4*v*fmax*tau*failure+(tau*fmax)**2*failure/mu)
    three_body=sum(4*copies*shells(3+m) for m,copies in sectors.items())
    assert three_body==1860
    assert impulse_error<tau*mean_f6 and work_error<2*v*tau*mean_f6
    return {"microstates_by_measured_force_in_units_minus_zero_plus":
              {"four":[four["octet",3],four["vacuum",0],four["octet",1]],
               "six":[six["octet",3],six["vacuum",0],six["octet",1]]},
            "four_conditional_mean_f":str(mean_f),"four_conditional_mean_rf":str(mean_rf),
            "four_conditional_shift_ratios":{str(m):str(p) for m,p in r.items()},
            "six_mean_force":str(mean_f6),"protected_pulse":six_mechanical,
            "extra_three_port_force_coefficient":str(F(three_body,sum(six.values()))),
            "illustrative_worst_unconditional_errors":{"right_mean_impulse":str(impulse_error),
                                 "opposed_preload_mean_work_difference":str(work_error)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check or path.exists():
        if path.read_bytes()!=raw:
            raise SystemExit("results differ")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2419 main",hashlib.sha256(raw).hexdigest()[:12])
