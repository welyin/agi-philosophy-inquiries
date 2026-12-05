"""Exact fusion recurrences, orientation freedom, stability and a reachable held-out irrep."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def dimension(p, q):
    return (p + 1) * (q + 1) * (p + q + 2) // 2


def quadratic(p, q):
    return F(p*p + p*q + q*q + 3*(p+q), 4)


def cubic(p, q):
    return F((p-q)*(2*p+q+3)*(p+2*q+3), 20)


def children(p, q, conjugate):
    if conjugate:
        return [(q1, p1) for p1, q1 in children(q, p, False)]
    return [(i, j) for i,j in ((p+1,q),(p-1,q+1),(p,q-1)) if min(i,j) >= 0]


def weighted(energy, p, q, conjugate):
    return sum(F(dimension(*rs), 3*dimension(p,q)) * energy(*rs)
               for rs in children(p,q,conjugate))


def reconstruct(depth, forward, backward):
    energy = {(0,0):F(0)}
    for level in range(1, depth+1):
        for p in range(level+1):
            q = level-p
            reverse = p == 0
            source = (0,q-1) if reverse else (p-1,q)
            increment = backward if reverse else forward
            total = 3*dimension(*source)*(energy[source]+increment)
            for child in children(*source,reverse):
                if child != (p,q):
                    total -= dimension(*child)*energy[child]
            energy[p,q] = total/dimension(p,q)
    return energy


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    # Polynomial differences have degree <=6 in each variable. This grid proves the identities
    # over Q; boundary values with a negative-one label are zero-dimensional.
    for p in range(7):
        for q in range(7):
            for reverse in (False,True):
                assert sum(dimension(*c) for c in children(p,q,reverse)) == 3*dimension(p,q)
                assert weighted(quadratic,p,q,reverse) == quadratic(p,q)+1
                assert weighted(cubic,p,q,reverse) == cubic(p,q)+(-1 if reverse else 1)
    forward, backward = map(F,cfg["mean_increments_forward_reverse_for_finite_counterexample"])
    even, odd = (forward+backward)/2, (forward-backward)/2
    cap = max(cfg["finite_depths"])
    physical = reconstruct(cap,forward,backward)
    for (p,q), value in physical.items():
        assert value == even*quadratic(p,q)+odd*cubic(p,q)
    bounds = []
    for n in cfg["finite_depths"]:
        labels = [(p,k-p) for k in range(n+1) for p in range(k+1)]
        max_ratio = max(abs(cubic(*l))/quadratic(*l) for l in labels if l != (0,0))
        assert max_ratio == F(2*n+3,5)
        bounds.append({"depth":n,"max_odd_over_even_for_nonnegative_energies":str(1/max_ratio),
                       "minimum_for_registered_asymmetry":str(min(physical[l] for l in labels)),
                       "full_edge_dimension_if_all_these_sectors_are_retained":sum(dimension(*l)**2 for l in labels)})
    p,q=2,1
    def alternative(i,j):
        return quadratic(i,j)+cfg["hidden_energy_added_on_the_27_sector"]*int((i,j)==(2,2))
    for total in range(3):
        for i in range(total+1):
            for reverse in (False,True):
                assert weighted(alternative,i,total-i,reverse) == quadratic(i,total-i)+1
    ch=children(p,q,True)
    assert weighted(alternative,p,q,True)-weighted(quadratic,p,q,True)==F(3,5)
    # For an independently calibrated bilinear exchange, vacuum recovery after 3+anti3
    # and after three fundamentals fixes both isolated carrier offsets on the edge.
    coupling = F(3,2)
    cf = F(4,3)
    carrier = coupling*cf/2
    assert 2*carrier-coupling*cf == 3*carrier-coupling*3*cf/2 == 0
    for total in range(6):
        for i in range(total+1):
            j = total-i
            cr = cf*quadratic(i,j)
            for reverse in (False,True):
                costs = lambda u,v: carrier + coupling*(cf*quadratic(u,v)-cr-cf)/2
                assert weighted(costs,i,j,reverse) == carrier
                for child in children(i,j,reverse):
                    assert quadratic(i,j)+costs(*child)==quadratic(*child)
    return {"round":2340,"verified_polynomial_grid":[7,7],"triangular_recurrence_checked_through":cap,
            "finite_stability":bounds,
            "held_out_parent":[p,q],"held_out_orientation":"conjugate fundamental",
            "outcomes":[{"label":list(s),"dimension":dimension(*s),"weight":str(F(dimension(*s),3*dimension(p,q))),
                         "quadratic_energy":str(quadratic(*s))} for s in ch],
            "mean_after_fusion":str(weighted(quadratic,p,q,True)),
            "mean_after_hidden_central_shift":str(weighted(alternative,p,q,True)),
            "bilinear_example_coupling_and_single_carrier_energy":[str(coupling),str(carrier)],
            "empirical_observations":0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    raw = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path = HERE/"results.json"
    if check:
        if path.read_bytes()!=raw:
            raise ValueError("2340 rational results differ")
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    print("2340",sha256(raw).hexdigest()[:12])
