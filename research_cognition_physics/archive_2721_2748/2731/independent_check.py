"""Window Choi contraction with a freely chosen initial environment on a local ring."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def pairs_per_layer(size):
    """All matchings of nearest-neighbor ring edges, including the empty layer."""
    edges = [(i, (i+1) % size) for i in range(size)]
    return [selected for k in range(size//2+1) for selected in itertools.combinations(edges, k)
            if len({site for edge in selected for site in edge}) == 2*k]


def permute(layers, size):
    labels = list(range(size))
    for layer in layers:
        for i,j in layer:
            labels[i], labels[j] = labels[j], labels[i]
    return labels


def permutation_fidelity(labels, blocks):
    # An edge i -> j means the input from labeled station j actually arrived at i+1.
    outgoing = {i:j for i,j in enumerate(labels[1:blocks+1]) if j < blocks}
    cycles=0
    seen=set()
    for root in range(blocks):
        local=set()
        site=root
        while site in outgoing and site not in seen and site not in local:
            local.add(site)
            site=outgoing[site]
        if site in local:
            cycles+=1
        seen.update(local)
    # For this independent test the unaddressed cells are maximally mixed.
    return 4**(cycles-blocks)


def local_gate(U, site1, site2, gate, size):
    shape = (2,) * size + (2**size,)
    order = [site1,site2]+[i for i in range(size) if i not in (site1,site2)]+[size]
    tmp = U.reshape(shape).transpose(order).reshape(4,-1)
    return (gate @ tmp).reshape(shape).transpose(np.argsort(order)).reshape(U.shape)


def contracted_fidelity(U, size, blocks):
    # Outgoing B=1..blocks; incoming A=0..blocks-1. The environment may begin entangled.
    ins = list(range(blocks))
    outs = [i+1 for i in ins]
    order = outs+[i for i in range(size) if i not in outs]+[size+i for i in ins]+[
        size+i for i in range(size) if i not in ins]
    n, r = 2**blocks, 2**(size-blocks)
    tensor = U.reshape((2,)*(2*size)).transpose(order).reshape(n,r,n,r)
    W = np.einsum("axay->xy",tensor)
    return float((np.linalg.svd(W,compute_uv=False)[0]/n)**2), float(np.vdot(W,W).real/(r*n*n))


def unitary(rng):
    M=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
    Q,R=np.linalg.qr(M)
    return Q @ np.diag(np.diag(R)/np.abs(np.diag(R)))


def run():
    data=[]
    rng=np.random.default_rng(2731)
    swap=np.eye(4)[[0,2,1,3]]
    for size, depth in ((4,1),(7,2)):
        blocks=depth+1
        choices=pairs_per_layer(size)
        scores = [permutation_fidelity(permute(layers,size),blocks)
                  for layers in itertools.product(choices,repeat=depth)]
        assert max(scores)==.25
        best=0.
        for _ in range(12):
            U=np.eye(2**size,dtype=complex)
            for _layer in range(depth):
                for i,j in choices[rng.integers(len(choices))]:
                    U=local_gate(U,i,j,unitary(rng),size)
            opt, mixed=contracted_fidelity(U,size,blocks)
            assert mixed-1e-12<=opt<=.25+1e-12
            best=max(best,opt)
        # Shift all except the last designated input. A sequence of depth consecutive swaps.
        U=np.eye(2**size,dtype=complex)
        for i in reversed(range(depth)):
            U=local_gate(U,i,i+1,swap,size)
        opt,mixed=contracted_fidelity(U,size,blocks)
        assert np.allclose([opt,mixed],[.25,.25])
        # Compare a genuine permutation cycle's graph formula and direct Choi contraction.
        test=choices[-1]
        U=np.eye(2**size,dtype=complex)
        for i,j in test:
            U=local_gate(U,i,j,swap,size)
        _,mixed_check=contracted_fidelity(U,size,blocks)
        assert abs(mixed_check-permutation_fidelity(permute([test],size),blocks))<1e-12
        data.append({"sites":size,"depth":depth,"window":blocks,
                     "exhaustive_permutation_layer_schedules":len(scores),
                     "max_maximally_mixed_environment_permutation_score":max(scores),
                     "random_local_unitary_trials":12,"largest_optimized_environment_score":round(best,9),
                     "sharp_optimized_and_mixed_scores":[round(opt,9),round(mixed,9)]})
    return {"round":2731,"independent_window_checks":data}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    raw=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==target.read_bytes()
    else:
        target.write_bytes(raw)
    print("2731 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
