"""Neighboring original material paths: direct, wrong, missing and two signed interference reads."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
p = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Z = np.diag([1,-1])
plus = np.array([1,1])/math.sqrt(2)
minus = np.array([1,-1])/math.sqrt(2)


def transfer_kraus():
    a,d = p["direct_correct"]
    b,c = p["direct_crossed"]
    z = p["correct_environment_overlap"]
    mats = [np.diag([math.sqrt(a),z*math.sqrt(d)]),
            np.diag([0,math.sqrt((1-z*z)*d)]),
            np.array([[0,0],[math.sqrt(b),0]]),
            np.array([[0,math.sqrt(c)],[0,0]])]
    mats = [np.vstack([m,np.zeros(2)]) for m in mats]
    for j,loss in enumerate((1-a-b,1-d-c)):
        v=np.zeros((3,2))
        v[2,j]=math.sqrt(loss)
        mats.append(v)
    return mats


def outputs(mats):
    output_size=mats[0].shape[0]
    assert np.allclose(sum(m.conj().T@m for m in mats),I)
    def population(state, projection):
        target=np.zeros(output_size,dtype=complex)
        target[:2]=projection
        return sum(abs(np.vdot(target,m@state))**2 for m in mats)
    correct=[population(I[j],I[j]) for j in range(2)]
    crossed=[population(I[j],I[1-j]) for j in range(2)]
    bright=[[population(s,v) for v in (plus,minus)] for s in (plus,minus)]
    fidelity=sum(abs(np.trace(m[:2,:]))**2 for m in mats)/4
    return {"correct":correct,"crossed":crossed,"analyzer_plus_minus_by_input":bright,
            "target_Choi_overlap":fidelity}


def bound(obs, direct_uncertainty, visibility_uncertainty):
    a,d = [max(0.,s-direct_uncertainty) for s in obs["correct"]]
    b,c = [min(1.,s+direct_uncertainty) for s in obs["crossed"]]
    read=obs["analyzer_plus_minus_by_input"]
    t=((read[0][0]-read[0][1])-(read[1][0]-read[1][1]))/2
    r=t-visibility_uncertainty-math.sqrt(b*c)
    fe=max(0.,(a+d+2*r)/4)
    # p^2 a+(1-p)^2 d+2p(1-p)r decomposes into Bernstein linear endpoint
    # interpolation minus p(1-p)(a+d-2r). Use only lower values throughout.
    norm_squared=max(0.,min(a,d)-max(0.,a+d-2*r)/4)
    worst=max(0.,math.sqrt(norm_squared)-(math.sqrt(b)+math.sqrt(c))/2)**2
    return {"signed_contrast":t,"correct_path_real_cross_min":r,"process_fidelity_min":fe,
            "arbitrary_pure_input_and_reference_fidelity_min":worst}


def plus_only_counterexample():
    pz=p["one_preparation_counterexample_basis_correct"]
    random_flip=[math.sqrt(pz)*I,math.sqrt(1-pz)*X]
    H=np.column_stack((plus,minus))
    amp=2*pz-1
    toward_plus=[H@np.diag([1,amp])@H.T, H@np.array([[0,math.sqrt(1-amp**2)],[0,0]])@H.T]
    a,b=outputs(random_flip),outputs(toward_plus)
    assert np.allclose(a["correct"],b["correct"]) and np.allclose(a["crossed"],b["crossed"])
    assert np.allclose(a["analyzer_plus_minus_by_input"][0],b["analyzer_plus_minus_by_input"][0])
    return {"probabilistic_swap":a,"relaxation_toward_symmetric_input":b}


def stored_path():
    # Output material mode is the first qubit, hidden analyzer memory is the second.
    blank=np.array([1,0])
    encoded=np.column_stack([np.kron(I[j],I[j]) for j in range(2)])
    conditional_flip=np.eye(4)[[0,1,3,2]]
    reduced=[np.kron(I, m[None,:])@encoded for m in I]
    after=[np.kron(I, m[None,:])@conditional_flip@encoded for m in I]
    terminal=outputs(after)
    direct=outputs(reduced)
    assert abs(terminal["target_Choi_overlap"]-1)<1e-12
    assert abs(direct["target_Choi_overlap"]-.5)<1e-12
    return {"material_port_before_memory_eraser":direct,"memory_assisted_terminal":terminal,
            "pi_phase_mismatch_before_same_laser_unwinds":outputs([Z])["target_Choi_overlap"]}


def run():
    mats=transfer_kraus()
    obs=outputs(mats)
    alpha=p["total_failure_probability"]
    n=p["independent_shots_per_setting"]
    err=math.sqrt(math.log(2*p["bernoulli_estimates"]/alpha)/(2*n))
    window=2*(err+p["combined_effect_calibration_per_bright_probability"])+2*math.sin(
            p["independent_relative_phase_error_rad"]/2)
    exact=bound(obs,0.,0.)
    finite=bound(obs,err+p["combined_direct_probability_calibration"],window)
    assert obs["target_Choi_overlap"]>=exact["process_fidelity_min"]>=finite["process_fidelity_min"]
    # Check against sampled mixed logical marginals, i.e. purifications with unknown partners.
    rng=np.random.default_rng(3853)
    worst=1.
    for _ in range(2000):
        vector=rng.normal(size=(2,2))+1j*rng.normal(size=(2,2))
        rho=vector@vector.conj().T
        rho/=np.trace(rho)
        f=sum(abs(np.trace(rho@m[:2,:]))**2 for m in mats)
        worst=min(worst,f)
    assert worst >= exact["arbitrary_pure_input_and_reference_fidelity_min"]
    return {"scope":"synthetic finite simultaneous validation plan", "material_port_observables":obs,
            "no_uncertainty_bounds":exact,"finite_design_bounds":finite,"one_Bernoulli_halfwidth":err,
            "signed_contrast_total_halfwidth":window,"launches":n*p["settings"],
            "single_input_fringe_underdetermines_process":plus_only_counterexample(),
            "analyzer_remembers_input":stored_path()}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return 0. if abs(value)<1e-14 else float(format(value,".10g"))
    return value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    new=json.dumps(clean(run()),indent=2,ensure_ascii=False)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if new!=target.read_text(encoding="utf-8"):
            raise SystemExit("3853 recorded results differ")
        print("3853 independent results match")
    else:
        target.write_text(new,encoding="utf-8")
