"""Original Bell partner of a tunnelling support and a fixed electronic receiver."""
import argparse
from pathlib import Path
import importlib.util
import math
import json
import os
import sys

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def partial_transpose(state):
    d = len(state)//2
    return state.reshape(2,d,2,d).transpose(2,1,0,3).reshape(2*d,2*d)


def specimens(cfg):
    parent = read(cfg["parent"])
    source = importlib.util.spec_from_file_location("finite_sheet",HERE/cfg["sheet_builder"])
    model = importlib.util.module_from_spec(source)
    source.loader.exec_module(model)
    sample = model.Sample(parent["flux"],read(cfg["sheet"]),read(cfg["electrode"]))
    _,_,bare = sample.matrices(*parent["twists_rad"])
    def occ(pos):
        return sample.occ[:,pos[0]+sample.nx*pos[1]]
    a,b = (occ(parent[s]) for s in ("A","B"))
    parked = bare+np.diag(sample.u*a)
    energies, vec = np.linalg.eigh(parked)
    factors = {}
    for T in cfg["temperatures_K"]:
        w = np.exp(-(energies-energies[0])*sample.v_hz*model.HK/T)
        factors[T] = vec*np.sqrt(w/w.sum())
    return sample.v_hz,parked,b-a,b,factors


def evolve(parked,d,b,q,wire,hw):
    sectors = []
    for x in (-q,+q):
        h = parked+np.diag(x*d)
        if wire == "b":
            z = np.exp(-1j*x*b)
            h = z[:,None]*h*z.conj()
        sectors.append(h)
    coupling = -hw*np.eye(len(d))/2
    return np.linalg.eigh(np.block([[sectors[0],coupling],[coupling,sectors[1]]]))


def reduced(propagator, thermal):
    d = len(thermal)
    # Branch label r is exactly the untouched reference. Last axis purifies the electrons.
    psi = (propagator.reshape(2,d,2,d).transpose(2,0,1,3) @ thermal)/math.sqrt(2)
    sr = psi.reshape(4,-1)
    er = psi.transpose(0,2,1,3).reshape(2*d,-1)
    rho_sr,rho_er = sr@sr.conj().T, er@er.conj().T
    assert abs(np.trace(rho_er)-1)<1e-11
    return rho_sr,rho_er


def benchmark(frequency, t):
    angle = np.pi*frequency*t/1000
    return np.array([math.cos(angle),1j*math.sin(angle),1j*math.sin(angle),math.cos(angle)])/math.sqrt(2)


def experiment(cfg):
    scale,parked,d,b,factors = specimens(cfg)
    spectra = {(wire,nu):evolve(parked,d,b,cfg["dimensionless_stroke"],wire,nu*1e6/scale)
               for wire in ("a","b") for nu in cfg["tunnel_MHz"]}
    def reduced_at(key):
        wire,nu,t,T = key
        levels,vec = spectra[wire,nu]
        phases = np.exp(-2j*np.pi*(levels-levels[0])*scale*t*1e-9)
        return reduced((vec*phases)@vec.conj().T, factors[T])
    training = cfg["training"]
    train = tuple(training[k] for k in ("wire","tunnel_MHz","time_ns","temperature_K"))
    _, reference = reduced_at(train)
    levels,basis = np.linalg.eigh(partial_transpose(reference))
    witness = basis[:,0]
    _, schmidt, vh = np.linalg.svd(witness.reshape(2,-1),full_matrices=False)
    electronic = vh.T
    frame = np.kron(np.eye(2),electronic)
    assert np.linalg.norm(frame@(frame.conj().T@witness)-witness) < 1e-10
    projected_witness = frame.conj().T@witness
    pauli = [np.eye(2), 1j*np.array([[0,1],[1,0]]), np.array([[0,1],[-1,0]]), 1j*np.diag([1,-1])]
    maximally_entangled_basis = np.stack([s.T.ravel()/math.sqrt(2) for s in pauli],axis=1)
    training_pair = frame.conj().T@reference@frame
    rotation_problem = maximally_entangled_basis.conj().T@training_pair@maximally_entangled_basis
    _, rotations = np.linalg.eigh(rotation_problem.real)
    receiver_bell = maximally_entangled_basis@rotations[:,-1]
    out = {"training_lowest_pt_eigenvalue":float(levels[0]),
           "training_two_low_eigenvalue_gap":float(levels[1]-levels[0]),
           "training_schmidt_values":schmidt.tolist(),"holdouts":{}}
    for wire,nu in spectra:
        for t in cfg["times_ns"]:
            for T in cfg["temperatures_K"]:
                sr,er = reduced_at((wire,nu,t,T))
                f = frame.conj().T@er@frame
                applied = partial_transpose(f)
                p = np.trace(f).real
                wit = np.vdot(projected_witness,applied@projected_witness).real
                recovered = benchmark(nu,t)
                bell = np.vdot(recovered,sr@recovered).real
                # The rejected branch outputs a locally prepared maximally mixed qubit.
                deterministic = np.vdot(receiver_bell,f@receiver_bell).real+(1-p)/4
                success_extremes = 2*np.linalg.eigvalsh(np.trace(f.reshape(2,2,2,2),axis1=1,axis2=3))
                # Probability in the + rail if reference was known to have started on -.
                flip = 2*sr[1,1].real
                srneg = -np.minimum(np.linalg.eigvalsh(partial_transpose(sr)),0).sum()
                elneg = -np.minimum(np.linalg.eigvalsh(applied/p),0).sum()
                assert 0 <= p <= 1 and -1e-10 <= flip <= 1+1e-10
                out["holdouts"][f"{wire}_{nu}_{t}_{T}"]={
                    "prob_plus_if_started_minus":flip, "support_bare_rotation_Bell_fidelity":bell,
                    "support_negativity":srneg,"electronic_fixed_filter_success":p,
                    "electronic_heralded_negativity":elneg,"fixed_witness_unconditional":wit,
                    "receiver_success_any_input_range":success_extremes.tolist(),
                    "receiver_fixed_decoder_deterministic_Bell_fidelity":deterministic}
    return out


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(close(u,v) for u,v in zip(x,y))
    return math.isclose(x,y, rel_tol=1e-6, abs_tol=5e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    results = experiment(read("independent_inputs.json"))
    if args.check:
        assert close(results,read("independent_results.json"))
        print("3790 calibrated two-level electron receiver and unchanged reference tracked")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
