from pathlib import Path
import argparse
import json
import math

import numpy as np


q=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding="utf8"))


def run():
    c=read(q/"inputs.json")
    unit=read(q/c["absolute_units"])
    e=unit["old_receiver_gap_GeV"]
    n=math.ceil(e/c["cell_energy_span_GeV"])
    d=e/n
    assert d<=c["cell_energy_span_GeV"]<e/(n-1)
    rows=[]
    for case in read(q/c["thermal_histories"])["rows"]:
        p=case["population"]
        alpha=math.log((1-p)/p)
        # A hypothetical full Gibbs bath with exactly this logical ratio.
        logz=math.log1p(math.exp(-alpha/n))
        logcode=math.log1p(math.exp(-alpha))-n*logz
        assert logcode<-1e8
        # Add the same energy penalty to all off-code words as a benchmark.
        logoff=n*logz+math.log1p(-math.exp(logcode))
        logW=math.log1p(math.exp(-alpha))
        logodds=math.log((1-c["declared_max_leakage"])/c["declared_max_leakage"])
        penalty=(logoff-logW+logodds)/alpha
        rows.append(dict(initial_population=p,full_product_log10_code_weight=logcode/math.log(10),
                         benchmark_uniform_penalty_over_logical_gap=penalty))
    support=math.ceil(unit["minimum_total_bandwidth_GeV"]/d)
    assert support<=n
    return dict(cells_per_encoded_cargo=n,physical_gap_per_cell_GeV=d,
                minimum_cells_locally_seeing_time_change=support,
                whole_code_gap_GeV=e,gibbs_rows=rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args();x=run();f=q/"results.json"
    if args.check:
        old=read(f)
        for k in x.keys()-{"gibbs_rows"}:np.testing.assert_allclose(x[k],old[k],rtol=2e-13)
        for a,b in zip(x["gibbs_rows"],old["gibbs_rows"]):
            for k in a:np.testing.assert_allclose(a[k],b[k],rtol=2e-13)
    else:f.write_text(json.dumps(x,indent=2)+"\n",encoding="utf8")
    print("2835: encoded cargo, local time support and thermal cost of the actual phase space")
