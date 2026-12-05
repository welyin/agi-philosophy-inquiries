"""Check physical occupation flags and coherent decoding on two dressed stars."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B = np.array([1., 1., 1., 0.]) / math.sqrt(3)
HUB = np.array([0., 0., 0., 1.])
DARK = np.eye(4) - np.outer(B,B) - np.outer(HUB,HUB)


def star(mu, detuning):
    omega = detuning+2*mu
    z = mu/omega
    s, c = math.sqrt(z), math.sqrt(1-z)
    coupling = math.sqrt(mu*(detuning+mu)/3)
    ground, upper = c*B-s*HUB, s*B+c*HUB
    ham = np.zeros((4,4))
    ham[3,3] = detuning
    ham[:3,3] = ham[3,:3] = coupling
    assert np.allclose(ham@ground,-mu*ground)
    assert np.allclose(ham@upper,(detuning+mu)*upper)
    rotation = DARK + c*(np.outer(B,B)+np.outer(HUB,HUB)) + s*(np.outer(HUB,B)-np.outer(B,HUB))
    assert np.allclose(rotation@ground,B) and np.allclose(rotation@upper,HUB)
    return z, omega, ground, upper, ham, rotation


def tags(sign):
    u = np.zeros((16,2))
    mid = np.array([1,1])/math.sqrt(2)
    leaves = [np.array([1.,0.]), np.array([0.,1.]), mid]
    for a in range(4):
        for b in range(4):
            u[4*a+b] = leaves[(a-b)%3] if a<3 and b<3 else sign*mid
    return u


def exercise(mu, detuning):
    z, omega, ground, upper, ham, rot = star(mu,detuning)
    p_up = np.outer(upper,upper)
    p_lo = np.eye(4)-p_up
    upper_count = np.kron(p_up,np.eye(4))+np.kron(np.eye(4),p_up)
    dark_count = np.kron(DARK,np.eye(4))+np.kron(np.eye(4),DARK)
    excitation = np.kron(ham,np.eye(4))+np.kron(np.eye(4),ham)+2*mu*np.eye(16)
    joint_rot = np.kron(rot,rot)
    m = (1+math.sqrt(2))/3
    seed = np.kron(ground,ground)
    label_plus, label_minus = tags(1), tags(-1)
    assert np.allclose(abs(label_plus)**2,abs(label_minus)**2)
    out = {}
    for sign,name in [(1,"aligned_centre"),(-1,"opposed_centre")]:
        label = tags(sign)
        post = seed[:,None]*label
        def expectation(state, observable):
            return float(np.vdot(state,observable@state).real)
        n_upper = expectation(post,upper_count)
        n_dark = expectation(post,dark_count)
        total = expectation(post,excitation)
        assert abs(n_upper-2*z*(1-z)**2*(1-sign*m)**2)<1e-12
        assert abs(n_dark-2*(1-z)**2*(1-m*m))<1e-12
        assert abs(total-(mu*n_dark+omega*n_upper))<2e-12
        protected = joint_rot.T @ ((joint_rot@seed)[:,None]*label)
        res = expectation(protected,excitation)
        assert abs(res-2*mu*(1-m*m))<2e-12 and abs(expectation(protected,upper_count))<1e-12
        # Each full-space Kraus leaf image intertwines the corresponding 9D
        # ideal readout, guaranteeing the same map on an arbitrary reference.
        embed = joint_rot.T @ np.kron(np.eye(4)[:,:3],np.eye(4)[:,:3])
        labels9 = label[[4*a+b for a in range(3) for b in range(3)]]
        for j in range(2):
            implemented = joint_rot.T @ np.diag(label[:,j]) @ joint_rot @ embed
            assert np.linalg.norm(implemented-embed@np.diag(labels9[:,j]))<1e-12
            assert np.linalg.norm((np.eye(16)-np.kron(p_lo,p_lo))@implemented)<1e-12
        out[name]={"one_station_upper_probability":n_upper/2, "upper_contribution_both":omega*n_upper,
                   "dark_contribution_both":mu*n_dark,"true_total_both":total,
                   "reversibly_encoded_total_both":res}
    out["centre_weight"]=z
    out["one_link_coupling"]=math.sqrt(mu*(detuning+mu)/3)
    true_ratio = out["aligned_centre"]["one_station_upper_probability"]
    out["hits_for_99_percent_chance_at_least_one_upper_at_one_station"] = math.ceil(math.log(.01)/math.log1p(-true_ratio))
    # Two actual local 3-page occupation meters. Compare their delivered tags later.
    t = np.vstack((np.eye(3),np.ones(3)/math.sqrt(3)))
    post1=ground[:,None]*t
    probability=float(np.sum((upper@post1)**2))
    assert abs(probability-z*(1-z)*(1-1/math.sqrt(3))**2)<1e-13
    out["local_orthogonal_leaf_tag_both_upper_energy"]=2*omega*probability
    if detuning==21.:
        # The certified Gibbs state is thermal only within the decoded low band.
        phases = np.exp(2j*np.pi*np.arange(3)/3)/math.sqrt(3)
        modes = [ground, np.append(phases,0), np.append(phases.conj(),0)]
        thermal = []
        for sector in range(3):
            momenta = [(k,(sector-k)%3) for k in range(3)]
            weights = np.exp([-mu*((k!=0)+(l!=0))/24 for k,l in momenta])
            weights /= weights.sum()
            row = []
            for label in [label_plus,label_minus]:
                n_high = 0.
                for pk,(k,l) in zip(weights,momenta):
                    state = np.kron(modes[k],modes[l])[:,None]*label
                    n_high += pk*expectation(state,upper_count)
                row.append(omega*n_high)
            bright_term = sum(pk*((k==0)*(1-z*(l==0))+(l==0)*(1-z*(k==0)))
                              for pk,(k,l) in zip(weights,momenta))
            raw_floor = omega*z*(1-z)*(1-m)**2*bright_term
            assert row[0]>=raw_floor and row[1]>row[0]
            thermal.append({"total_quasimomentum":sector,"arbitrary_centre_upper_energy_floor":raw_floor,
                            "explicit_aligned_and_opposed_upper_energies":row})
        out["conditional_low_band_Gibbs_at_kBT_24K_per_hit"]=thermal
    return out


def stable(v):
    if isinstance(v,dict):
        return {k:stable(x) for k,x in v.items()}
    if isinstance(v,list):
        return [stable(x) for x in v]
    if isinstance(v,float):
        return round(v,11)
    return v


def results():
    mu=1.5
    detunings=[12.,21.,120.]
    return stable({"unit":"K; upper population per hit at one station; energies per hit summed over both",
                   "single_station_low_gap":mu, "detuning_cases":{str(d):exercise(mu,d) for d in detunings},
                   "fixed_gap_large_detuning_upper_energy_lower_bound":2*mu*(1-(1+math.sqrt(2))/3)**2,
                   "finite_clamp_error_001_limit_lower_bound":2*mu*(1-(1+math.sqrt(2+4*math.sqrt(.01*.99)))/3)**2})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    raw=json.dumps(results(),ensure_ascii=False,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=json.loads(raw):
            raise SystemExit("independent results differ")
    else:
        path.write_text(raw,encoding="utf-8")
    print("2134 independent",hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
