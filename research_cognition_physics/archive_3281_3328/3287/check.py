"""Resolve a stationary ring's magnetic/elastic transition lines using a finite impulse record."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def infer_tree(pairs, amplitude, product, lines):
    """The signed commutator area equals minus twice a population difference times Im(Iij Fji)."""
    design=np.zeros((4,4))
    rhs=np.ones(4)
    for row,line in enumerate(lines):
        i,j=pairs[line]
        design[row,i],design[row,j]=1.,-1.
        rhs[row]=-amplitude[line]/(2*product[line])
    design[-1]=1.
    return np.linalg.solve(design,rhs),design


def solve(cfg):
    t=cfg["real_bonds"]
    forward=np.diag(t[:3],-1); forward[0,-1]=t[-1]
    h=np.diag(cfg["onsite"])-forward-forward.T
    current=1j*(forward-forward.T)/4
    force=np.zeros((4,4))
    force[2,1]=force[1,2]=-cfg["edge_slope"]
    e,vec=np.linalg.eigh(h)
    cur,frc=vec.T@current@vec, vec.T@force@vec
    pairs=list(combinations(range(4),2))
    left,right=np.array(pairs).T
    gap=e[right]-e[left]
    cross=np.imag(cur[left,right]*frc[right,left])
    assert min(abs(cross))>1e-6
    times=cfg["response_sample_start"]+cfg["response_sample_spacing"]*np.arange(cfg["response_sample_count"])
    cosine=np.cos(np.outer(times,gap))
    decoder=np.linalg.pinv(cosine)
    np.testing.assert_allclose(decoder@cosine,np.eye(6),atol=3e-15)
    # Pick a population tree from the known transducers alone, before using any state data.
    def tree_score(selection):
        edges=np.eye(4)[left]-np.eye(4)[right]
        if np.linalg.matrix_rank(edges[list(selection)])<3:
            return -1.
        return min(abs(cross[list(selection)]))
    tree=max(combinations(range(6),3),key=tree_score)
    def work(pop):
        def record(time):
            a=(np.exp(1j*e*time)[:,None]*cur)*np.exp(-1j*e*time)[None,:]
            corr=pop@np.diag(a@frc)
            return -2*corr.imag,corr.real
        retarded=np.array([record(s)[0] for s in times])
        amp=decoder@retarded
        np.testing.assert_allclose(amp,-2*(pop[left]-pop[right])*cross,atol=1e-15)
        inferred,system=infer_tree(pairs,amp,cross,tree)
        np.testing.assert_allclose(inferred,pop,atol=3e-12)
        error_lines=abs(decoder).sum(axis=1)*cfg["max_error_per_response_sample"]
        rhs_error=np.r_[error_lines[list(tree)]/(2*abs(cross[list(tree)])),0.]
        error_population=abs(np.linalg.inv(system))@rhs_error
        i,j=cfg["calibration_pair"]; beta=np.log(inferred[i]/inferred[j])/(e[j]-e[i])
        noise_sine=(inferred[left]+inferred[right])*cross
        thermal_sine=-amp/(2*np.tanh(beta*gap/2))
        direct=np.array([record(s) for s in cfg["holdout_times"]])
        sine=np.sin(np.outer(cfg["holdout_times"],gap))
        np.testing.assert_allclose(sine@noise_sine,direct[:,1],atol=2e-15)
        return {"populations_recovered":inferred.tolist(),"population_error_upper":error_population.tolist(),
                "temperature_from_first_pair_beta":beta,"line_ratios":(inferred[right]/inferred[left]).tolist(),
                "gibbs_ratios_from_first_pair":np.exp(-beta*gap).tolist(),"impulse_cosine_coefficients":amp.tolist(),
                "noise_sine_coefficients":noise_sine.tolist(),"thermal_noise_from_response":thermal_sine.tolist(),
                "direct_impulse_holdouts":direct[:,0].tolist(),"direct_symmetrized_noise_holdouts":direct[:,1].tolist(),
                "temperature_only_conversion_of_impulse_holdouts":(sine@thermal_sine).tolist()}
    pop=np.exp(-cfg["comparison_inverse_temperature"]*(e-e[0]));pop/=pop.sum()
    other=pop.copy()
    transfer=cfg["alternative_occupation_transfer_from_3_to_2"]
    other[3]-=transfer;other[2]+=transfer
    assert min(other)>0
    gibbs,comparison=work(pop),work(other)
    np.testing.assert_allclose(gibbs["noise_sine_coefficients"],gibbs["thermal_noise_from_response"],atol=2e-15)
    assert max(abs(np.array(comparison["noise_sine_coefficients"])-comparison["thermal_noise_from_response"]))>1e-4
    return {"energies":e.tolist(),"pairs":pairs,"energy_differences":gap.tolist(),
            "current_force_imaginary_products":cross.tolist(),"spanning_tree":[pairs[l] for l in tree],
            "finite_window_condition_number":np.linalg.cond(cosine),
            "gibbs":gibbs,"stationary_with_same_first_pair_ratio":comparison}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=4e-13,rtol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=solve(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3287 signed mixed impulses, population recovery, KMS and nonequilibrium holdouts checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
