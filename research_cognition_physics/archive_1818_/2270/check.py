"""Three-port endpoint predictions using only energy gaps and one directed comparison."""
import argparse
import json
import math
import runpy
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def assemble(cfg, assisted=False):
    h=np.zeros((8,8),complex)
    for word in range(8):
        n=[(word>>i)&1 for i in range(3)]
        h[word,word]=np.dot(n,cfg["site_energies"])+sum(
            v*n[i]*n[j] for (i,j),v in zip(cfg["oriented_edges"],cfg["pair_interactions"]))
        for (i,j),size,angle in zip(cfg["oriented_edges"],cfg["coupling_sizes"],cfg["phases"]):
            if n[i]==0 and n[j]==1:
                target=word^(1<<i)^(1<<j)
                phase=-angle if assisted and sum(n)==2 else angle
                h[target,word]=size*np.exp(1j*phase)
                h[word,target]=h[target,word].conjugate()
    return h


def kernel(energies,t):
    gaps=[energies[j]-energies[i] for i,j in ((0,1),(1,2),(0,2))]
    return 2*t**3*np.prod([np.sinc(g*t/(2*math.pi)) for g in gaps])


def diff(h,t):
    e,v=np.linalg.eigh(h)
    u=(v*np.exp(-1j*e*t))@v.conj().T
    p=abs(u)**2
    return p[1,0]-p[0,1], p


def seed_readout(whole, t):
    seed_dir = HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
    sys.path.insert(0, str(seed_dir))
    try:
        encode = runpy.run_path(str(seed_dir / "quantum_recursive_ports.py"))["ENCODE"]
    finally:
        sys.path.pop(0)
    signs = {s: np.array([1, 1j*s])/np.sqrt(2) for s in (-1, 1)}
    kets = []
    for word in range(8):
        roles = [signs[1 if word & (1<<site) else -1] for site in range(3)]
        kets.append(np.kron(np.kron(roles[0],roles[1]),roles[2]))
    decoder = np.array(kets).conj()
    eigenvalues, basis = np.linalg.eigh(whole)
    unitary = (basis*np.exp(-1j*t*eigenvalues))@basis.conj().T
    answer = {}
    for name, arrival, input_words in (
        ("left", np.kron(encode,np.eye(2))@encode, (1,6)),
        ("right", np.kron(np.eye(2),encode)@encode, (5,2)),
    ):
        prepared = decoder@arrival@np.column_stack([signs[1],signs[-1]])
        assert np.allclose(prepared,np.eye(8)[:,input_words])
        after = unitary@prepared
        assert np.allclose(after.conj().T@after,np.eye(2))
        particle_column = 0 if name=="left" else 1
        p = abs(after[[1,2,4],particle_column])**2
        q = abs(after[[6,5,3],1-particle_column])**2
        affinity = np.sqrt(p*q).sum()
        costs = [int(word).bit_count()-initial for word,initial in zip(input_words,(1,0))]
        assert costs == ([0,2] if name=="left" else [1,1])
        # The five ready balances 2..6 and both translations fit in 0..6.
        payments = [np.eye(7)[:,np.arange(2,7)-cost] for cost in costs]
        overlap = payments[0].T@payments[1]
        flat = np.ones(5)/np.sqrt(5)
        flat_overlap = float(flat@overlap@flat)
        # Nonnegative shift matrix: triangle inequality removes arbitrary phases.
        best_overlap = np.linalg.eigvalsh((overlap+overlap.T)/2)[-1]
        output_order = input_words[0].bit_count()-input_words[1].bit_count()
        assert output_order == (-1 if name=="left" else 1)
        # Each retained flag is the location of the single exceptional bit.
        # Its two output columns have disjoint supports, whichever sign was input.
        for site in range(3):
            retained = after[[1<<site,7^(1<<site)],:]
            assert abs((retained.conj().T@retained)[0,1])<1.e-12
        answer[name] = {"input_word_for_plus_minus":list(input_words),
            "particle_endpoints":[round(float(x),9) for x in p],
            "vacancy_endpoints":[round(float(x),9) for x in q],
            "best_partner_entanglement_fidelity_with_classical_endpoint":round(float((1+affinity)/2),9),
            "excitation_cost_for_plus_minus":costs,
            "root_offdiagonal_output_number_order":output_order,
            "five_level_flat_source_overlap":round(flat_overlap,9),
            "five_level_optimum_source_overlap":round(float(best_overlap),9),
            "partner_fidelity_after_inaccessible_flat_source_and_endpoint":round(float((1+flat_overlap*affinity)/2),9),
            "partner_fidelity_after_optimal_five_level_source_and_endpoint":round(float((1+best_overlap*affinity)/2),9)}
    return answer


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    whole=assemble(cfg)
    rival=assemble(cfg,assisted=True)
    single=[1,2,4]
    holes=[6,5,3]
    h=whole[np.ix_(single,single)]
    hh=whole[np.ix_(holes,holes)]
    other=rival[np.ix_(holes,holes)]
    assert np.allclose(h,rival[np.ix_(single,single)]) and np.allclose(hh.conj(),other)
    e,eh=np.linalg.eigvalsh(h),np.linalg.eigvalsh(hh)
    product=h[0,1]*h[1,2]*h[2,0]
    cos_part=(sum(e**3)-sum(h.diagonal().real**3)-3*sum(
        (h[i,i].real+h[j,j].real)*abs(h[i,j])**2 for i,j in cfg["oriented_edges"]))/6
    assert abs(cos_part-product.real)<1.e-12
    t1,t2=cfg["calibration_time"],cfg["holdout_time"]
    cal,_=diff(h,t1)
    scale=kernel(eh,t2)/kernel(e,t1)
    blind=-scale*cal
    measured,p=diff(hh,t2)
    flip,p2=diff(other,t2)
    assert abs(blind-measured)<1.e-12 and abs(flip+blind)<1.e-12
    assert np.allclose(p2,p.T)
    for beta in (.01,1,8):
        def weights(matrix):
            energies,basis=np.linalg.eigh(matrix)
            pop=np.exp(-beta*(energies-energies.min()))
            return abs(basis)**2@(pop/sum(pop))
        assert np.allclose(weights(hh),weights(other))
    # Independent absolute scale and diagonal perturbations, including a degenerate real case.
    for shift in ([0,0,0],[1,-.3,.2],[-.7,.9,.13]):
        for t in (.01,.3,.72,1.11,2.9,10.5):
            for m in (h,hh,other,np.ones((3,3))):
                hm=m+np.diag(shift)
                d,_=diff(hm,t)
                q=hm[0,1]*hm[1,2]*hm[2,0]
                assert abs(d-kernel(np.linalg.eigvalsh(hm),t)*q.imag)<3.e-12
    def rounded(v): return round(float(v),9)
    tol=abs(scale)*cfg["calibration_asymmetry_tolerance"]
    return {"original_two_splits_and_endpoint_record":seed_readout(whole,t2),
            "particle_energies":[rounded(v) for v in e],"vacancy_energies":[rounded(v) for v in eh],
            "complex_loop_product_real_imag":[rounded(product.real),rounded(product.imag)],
            "particle_calibration_asymmetry":rounded(cal),"vacancy_signed_scale":rounded(-scale),
            "vacancy_blind_asymmetry":rounded(blind),"vacancy_direct_evolution":rounded(measured),
            "rival_vacancy_asymmetry":rounded(flip),
            "vacancy_conditional_interval_only_calibration_asymmetry_error":[rounded(blind-tol),rounded(blind+tol)],
            "kernel_particle_vacancy":[rounded(kernel(e,t1)),rounded(kernel(eh,t2))]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    path=HERE/"results.json"
    if parser.parse_args().check:
        if json.loads(path.read_bytes())!=result: raise SystemExit("2270 recomputation differs")
    else: path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2270 oriented transfer, particle and vacancy checked")
