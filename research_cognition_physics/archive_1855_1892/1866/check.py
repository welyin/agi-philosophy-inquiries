"""One paid bright/dark work cell, an actual finite Gibbs depot, and a successor's access."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())


def close(x,y):
    np.testing.assert_allclose(x,y,atol=3e-11,rtol=0)


def entropy(weights):
    return -sum(q*math.log(q) for q in weights if q>0)


def binom(n,k):
    return math.comb(n,k) if 0<=k<=n else 0


def depot(n,p,gap,beta):
    h=entropy([p,1-p])
    # Unconditioned address; K is the number actually found excited after the contact.
    P=[binom(n-1,k-1)*p**max(k-1,0)*(1-p)**(n-k) for k in range(n+1)]
    Q=[binom(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)]
    close(sum(P),1)
    D=sum(P[k]*math.log(k/(n*p)) for k in range(1,n+1))
    S=entropy(P)+sum(pk*math.log(binom(n,k)) for k,pk in enumerate(P))
    mutual=math.log(n)-sum(P[k]*math.log(k) for k in range(1,n+1))
    deposited=(1-p)*gap
    close(beta*deposited-(S-n*h),D)
    close(mutual+D,-math.log(p))
    close(S,(n-1)*h+mutual)
    D_upper=math.log1p((1-p)/(n*p))
    assert D<=D_upper+1e-12
    ky_fan=sum(min(binom(n,k),binom(n,k-1))*p**k*(1-p)**(n+1-k)/(n*p)
               for k in range(1,n+1))
    p_opt=p+ky_fan
    p_one=p+(1-p)/n
    assert p_one-2e-12<=p_opt<=min(1,p+1/n)+2e-12
    first=[]
    for k in range(1,n+1):
        none_before=(n-k+1)/n*(1-p)**(k-1)
        none_through=(n-k)/n*(1-p)**k
        first.append((1-p)*(none_before-none_through))
    close(p+sum(first),1)
    mean=sum(k*pk for k,pk in enumerate(P))
    var=sum((k-mean)**2*pk for k,pk in enumerate(P))
    close(var,(n-1)*p*(1-p))
    tv=.5*sum(abs(v-w) for v,w in zip(P,Q))
    group_cov=-(1-p)**2/n**2 if n>1 else None
    return dict(size=n,address_bits=int(math.log2(n)),bath_mean_energy_gain=deposited,
                W_energy_remaining=p*gap,W_entropy_gain_nats=h,
                depot_entropy_change=S-n*h,depot_excess_free_energy=D/beta,
                clausius_deficit_nats=D,renyi_upper_nats=D_upper,
                address_depot_mutual_information_nats=mutual,
                address_given_depot_nats=math.log(n)-mutual,
                all_address_known_restore=1,optimal_unlabelled_W_full=p_opt,
                single_named_cell_swap_restore=p_one,trace_distance_to_original_gibbs=tv,
                next_single_cell_excitation=p_one,next_two_distinct_covariance=group_cov,
                number_variance=var,variance_for_product_with_same_local_populations=n*p_one*(1-p_one),
                next_heat_after_n_independent_paid_contacts=deposited*(1-1/n)**n,
                noncyclic_first_occupied_control_entropy_nats=entropy([p]+first))


def enumerate_blocks(n,p):
    # Independent calculation directly from the randomized swap on microstates.
    probs=np.zeros(2**(n+1))
    for x in range(2**n):
        pr=p**x.bit_count()*(1-p)**(n-x.bit_count())/n
        for j in range(n):
            level=(x>>j)&1
            new=(x|1<<j)+(level<<n)
            probs[new]+=pr
            # Known address reverses this exact transition.
            assert ((new & (2**n-1)) & ~(1<<j)) | (level<<j) == x
    best=0.
    for k in range(n+2):
        indices=[index for index in range(len(probs)) if index.bit_count()==k]
        rank=sum(index>=2**n for index in indices)
        if rank:
            best+=sum(sorted(probs[indices],reverse=True)[:rank])
    close(probs.reshape(2,-1).sum(axis=1),[1-p,p])
    return best


def stress_check():
    # Shared one-cell stress may even be non-diagonal. Moving between slots
    # preserves all probes in the collective algebra, while local stress differs.
    h=np.array([[.2, .11+.28j],[.11-.28j,.7]])
    local=np.kron(h,np.eye(2))
    collective=local+np.kron(np.eye(2),h)
    swap=np.eye(4)[[0,2,1,3]]
    close(swap@collective,collective@swap)
    assert np.linalg.norm(swap@local-local@swap,2)>.1
    return np.linalg.norm(swap@local-local@swap,2)


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    if value is None or isinstance(value,int):
        return value
    return float(format(float(value),".12g"))


def run():
    paid=json.loads((HERE/CFG["paid_meter"]).read_bytes())["source"]
    mat=json.loads((HERE/CFG["local_material"]).read_bytes())
    old=json.loads((HERE/CFG["static_reference"]).read_bytes())
    gap=old["static"]["one_grid_energy_KG"]
    p=old["retuned"]["populations_before_after"][0]
    beta=math.log((1-p)/p)/gap
    # 1858 releases ten decimal places, 1865 twelve significant digits.
    np.testing.assert_allclose([gap,p,beta],[mat["heat_unit_from_same_field"]["gap"],
              mat["heat_unit_from_same_field"]["upper_probability"],mat["beta"]],rtol=0,atol=6e-11)
    close(gap,paid["single_X_energy"])
    rows=[depot(n,p,gap,beta) for n in CFG["population_of_depot"]]
    for row in rows:
        if row["size"] in CFG["exact_microstate_checks"]:
            close(row["optimal_unlabelled_W_full"],enumerate_blocks(row["size"],p))
    primary=next(row for row in rows if row["size"]==CFG["primary_size"])
    source_rate=mat["heat_unit_from_actual_1857_conditioned_six"]["single_gap_heat_unit_given_actual_two_four_parents"]
    base=mat["gap_x"]
    return clean(dict(gap_KG=gap,p=p,beta=beta,rows=rows,primary=primary,
            named_store=dict(prob_paid_given_44=paid["P_paid_X_per_four_four"],
                     prob_paid_given_raw=paid["P_paid_X_per_original_parent_trial"],
                     mean_bath_gain_per_raw_given_ready_depot=primary["bath_mean_energy_gain"]*paid["P_paid_X_per_original_parent_trial"],
                     mean_44_sources_for_depot=primary["size"]/source_rate,
                     mean_44_sources_if_work_ground_also_filtered=1/(source_rate*(1-p)),
                     mean_44_sources_for_one_paid_grid=1/paid["P_paid_X_per_four_four"],
                     lower_energy_of_depot_plus_work_geo=(primary["size"]+1)*base*.001),
            collective_probe=dict(commutator_norm=0,slot_resolved_commutator_norm=stress_check())))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    options=cli.parse_args()
    out=run()
    target=HERE/"results.json"
    if options.check:
        if json.loads(target.read_bytes())!=out:
            raise ValueError("1866 registration or finite-depot results changed")
        print("1866 PASS",hashlib.sha256(target.read_bytes()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
