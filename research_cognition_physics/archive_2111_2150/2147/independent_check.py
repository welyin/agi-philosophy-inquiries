"""Transferred sign coherence, split-address evidence, and exact paid filter reversal."""
import argparse, hashlib, json
from math import pi, sqrt
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
M,G=8,1.5


def lattice(a,b):
    h=np.diag(np.repeat([0.,3.,4.],M))
    d=np.zeros((M,M))
    for x in range(M):
        y=(x+1)%M
        for i,j,amp in ((x,M+x,G),(M+x,2*M+x,a),(M+y,2*M+x,b)):
            h[i,j]=h[j,i]=-amp
        d[x,x],d[x,y]=-a,-b
    fourth=np.linalg.matrix_power(h,4)[:M,:M]
    assert np.max(abs(fourth-G**2*d.T@d-np.eye(M)*(G**4+G**2*9)))<1e-13
    return h,d


def evolution(h,tau):
    vals,basis=np.linalg.eigh(h)
    return (basis*np.exp(-1j*vals*tau))@basis.T


def clean(x):
    return round(float(x),10) or 0.


def compute():
    hp,dp=lattice(.25,1.75)
    hm,dm=lattice(1.75,.25)
    he,de=lattice(1.,1.)
    assert np.allclose(dp.T@dp,dm.T@dm)
    assert not np.allclose(dp.T@dp,de.T@de)
    tau=pi
    up,um=(evolution(h,tau) for h in (hp,hm))
    assert np.max(abs(up[:2*M,:2*M]-um[:2*M,:2*M]))<2e-13
    def branches(u):
        col=u[:,0]
        return {"B_origin":clean(abs(col[2*M])**2),"B_left":clean(abs(col[3*M-1])**2),
                "neighbor_true_parent":clean(abs(col[1])**2)}
    plus,minus=branches(up),branches(um)
    assert plus["B_origin"]==minus["B_left"] and plus["B_left"]==minus["B_origin"]
    # Break the Gram contract but keep the three k=0 levels fixed across signs.
    tau2=5.
    A,B=(evolution(h,tau2)[1,0] for h in (he,hp))
    p,q=abs(A)**2,abs(B)**2
    accepted=(p+q)/2
    exact=min(p,q)
    K=np.diag([A,B])
    undo=np.diag([sqrt(exact)/A,sqrt(exact)/B])
    assert np.linalg.norm(undo,2)<=1+1e-13
    assert np.allclose(undo@K,sqrt(exact)*np.eye(2))
    max_bell=(sqrt(p)+sqrt(q))**2/(2*(p+q))
    return {
        "M":M,"E_P_C_B_over_J0":[0,3,4],"g_over_J0":G,
        "swap_of_physical_sign_hopping_strengths":{
            "plus_a_b":[.25,1.75],"minus_a_b":[1.75,.25],"time_hbar_over_J0":clean(tau),
            "plus":plus,"minus":minus,"bell_given_neighbor_true_parent":1,
            "signed_B_origin_population_difference":clean(plus["B_origin"]-minus["B_origin"]),
            "offdiagonal_neighbor_fourth_moment_J0_fourth":clean(G**2*.25*1.75)},
        "same_kzero_levels_but_different_Gram":{
            "plus_a_b":[1,1],"minus_a_b":[.25,1.75],"time_hbar_over_J0":tau2,
            "neighbor_given_plus":clean(p),"neighbor_given_minus":clean(q),
            "neighbor_for_initial_Bell":clean(accepted),
            "best_Bell_given_neighbor_any_deterministic_local_decoder":clean(max_bell),
            "best_exact_input_independent_heralded_success_whole_source":clean(exact),
            "postfilter_success_given_neighbor_initial_Bell":clean(exact/accepted),
            "physical_flag_success_amplitudes_magnitudes":[clean(abs(undo[0,0])),clean(abs(undo[1,1]))]},
        "if_calibrated_max_mode_magnitude_difference_over_J0":.002,
        "unconditional_wrong_Bell_bound_after_pi_time":clean((pi*.002)**2/4)
        }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(compute(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_text(encoding="utf-8")!=data:
            raise SystemExit("independent results differ")
    else:
        path.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
