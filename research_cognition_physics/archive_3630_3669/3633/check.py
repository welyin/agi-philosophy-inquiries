import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def rotations():
    cycles=np.roll(np.eye(3),1,axis=0)
    return [np.diag(d)@np.linalg.matrix_power(cycles,i) for i in range(3)
            for d in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))]

def compute(cfg):
    group=rotations()
    d=len(group)
    tag_plus=np.ones(d)/np.sqrt(d)
    orbital=3
    site_size=d*orbital
    # Columns use logical row a, Fourier column b and co-rotating orbital j.
    basis=np.zeros((site_size,3,9))
    for i,r in enumerate(group):
        for a in range(3):
            for b in range(3):
                basis[3*i:3*i+3,a,3*b:3*b+3]=np.sqrt(3/d)*r[a,b]*r
    np.testing.assert_allclose(basis.reshape(site_size,27).T@basis.reshape(site_size,27),
                               np.eye(27),atol=1e-12)
    embed=[basis[:,a,:] for a in range(3)]
    anc=np.eye(3).ravel()/np.sqrt(3)
    for a in range(3):
        np.testing.assert_allclose(embed[a]@anc,np.kron(tag_plus,np.eye(3)[a]),atol=1e-13)
    cells=8
    matrices=np.array(cfg["axis_seeds"])
    slopes=np.array(cfg["strain_slopes"])
    onsite=np.kron(cfg["tag_gap"]*(np.eye(d)-np.outer(tag_plus,tag_plus)),np.eye(3))
    def blocks(q):
        local=[onsite]
        for k in range(3):
            bond=np.zeros_like(onsite)
            for i,r in enumerate(group):
                bond[i*3:i*3+3,i*3:i*3+3]=r@(matrices[k]+q*slopes[k])@r.T
            local.append(bond)
        return local
    def network(local):
        size=len(local[0])
        h=np.kron(np.eye(cells),local[0])
        for s in range(cells):
            for axis in range(3):
                target=s^(1<<axis)
                if target>s:
                    a=slice(s*size,(s+1)*size);b=slice(target*size,(target+1)*size)
                    h[a,b]=local[1+axis];h[b,a]=h[a,b].T
        return h
    hs=[];large=[]
    for q in cfg["strain_values"]:
        local=blocks(q)
        reduced=[embed[0].T@b@embed[0] for b in local]
        for b,bsmall in zip(local,reduced):
            for va in embed:
                np.testing.assert_allclose(b@va,va@bsmall,atol=1e-13)
        hs.append(network(reduced))
        large.append(network(local))
    def pump(parts):
        mix=-cfg["support_gap"]/2*np.eye(len(parts[0]))
        return np.block([[parts[0],mix],[mix,parts[1]]])
    small=pump(hs)
    big=pump(large)
    small_eval,small_vec=np.linalg.eigh(small)
    big_eval,big_vec=np.linalg.eigh(big)
    site0=np.eye(cells)[0]
    source=np.kron(np.ones(2)/np.sqrt(2),np.kron(site0,anc))
    inputs=np.column_stack([np.kron(np.ones(2)/np.sqrt(2),np.kron(site0,va@anc)) for va in embed])
    joint=np.kron(np.array([[0,-1j],[1j,0]]),np.eye(cells*9))
    xop=np.kron(np.array([[0,1],[1,0]]),np.eye(cells*9))
    bare=-cfg["support_gap"]/2*xop
    out=[]
    for t in cfg["windows"]:
        psi=small_vec@(np.exp(-1j*small_eval*t)*(small_vec.T@source))
        truth=big_vec@(np.exp(-1j*big_eval*t)[:,None]*(big_vec.T@inputs))
        for a,va in enumerate(embed):
            expected=(psi.reshape(-1,9)@va.T).ravel()
            np.testing.assert_allclose(truth[:,a],expected,atol=2e-12)
        distant=psi.reshape(2,cells,9)[:,-1,:]
        hit=np.sum(abs(distant)**2)
        # Kraus blocks map the original bare orbital to the receiver orbital when tag and pump are ignored.
        maps=truth.reshape(2,cells,d,3,3)[:,-1,:,:,:].reshape(2*d,3,3)
        bare_fidelity=np.sum(abs(np.trace(maps,axis1=1,axis2=2))**2)/(9*hit)
        np.testing.assert_allclose(sum(m.conj().T@m for m in maps),hit*np.eye(3),atol=1e-12)
        mech=(np.vdot(psi,bare@psi)-np.vdot(source,bare@source)).real
        mat=(np.vdot(psi,(small-bare)@psi)-np.vdot(source,(small-bare)@source)).real
        np.testing.assert_allclose(mech+mat,0,atol=1e-12)
        out.append(dict(time=t,corner_probability=hit,bare_entanglement_fidelity=bare_fidelity,
            recovered_entanglement_fidelity=1.,support_y=np.vdot(psi,joint@psi).real,
            support_gain=mech,matter_and_bond_change=mat))
    return dict(readouts=out)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
