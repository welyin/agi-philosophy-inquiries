"""Two actual eight-leaf words, physical pair-exchange thermometer, and its endpoint."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


def cosine(quarters):
    return (1,0,-1,0)[quarters%4]


def kalib(u):
    even=u**4+(1-u)**4
    odd=u**4-(1-u)**4
    return even,odd,even*odd


def multiplicity_distribution(u, like, relative_cosine):
    # Commuting singlet tests on eight corresponding pairs. Compute their FULL
    # count distribution via the characteristic polynomial of all partial swaps.
    et,ot,_=kalib(u)
    moments=[like*u**k+(1-like)*(1-u)**k for k in range(8)]
    moments.append((et**2+ot**2+2*et*ot*relative_cosine)/4)
    counts=[F(0)]*9
    for k,f in enumerate(moments):
        for i in range(9-k):
            for j in range(k+1):
                counts[i+j]+=f*math.comb(8,k)*math.comb(8-k,i)*math.comb(k,j)*(-1)**j/256
    assert sum(counts)==1 and min(counts)>=0
    return counts


def heat_from_moments(u, like, relative_cosine):
    counts=multiplicity_distribution(u,like,relative_cosine)
    result=[F(0)]*3
    for m,prob in enumerate(counts):
        for w in (0,1):
            for r in (0,1):
                prior=(F(2,3) if w else F(1,3))*(F(1,4) if r else F(3,4))
                # Same W/R move across eight real pairs, 1/4 of whole runs OFF.
                q=(w-r) if m%2 else 0
                result[q+1]+=F(3,4)*prior*prob
                result[1]+=F(1,4)*prior*prob
    assert sum(result)==1
    return result


def thermometer(u, phase_a, phase_b):
    a,b=(F(1+cosine(phi),2) for phi in (phase_a,phase_b))
    return heat_from_moments(u,a*b+(1-a)*(1-b),cosine(phase_a-phase_b))


def one_geometry(u):
    cal_equal=thermometer(u,0,0)
    cal_opposite=thermometer(u,0,2)
    # Intrinsic phase difference +pi/2, with +/-pi/2 applied only at A.
    # Both sources are phase superpositions, not the pure calibration words.
    probe_plus=thermometer(u,3,1)
    probe_minus=thermometer(u,1,1)
    difference=[b-a for a,b in zip(cal_equal,cal_opposite)]
    assert difference==[b-a for a,b in zip(probe_minus,probe_plus)]
    # Input phases 2*pi/3 and pi/2. B has equal word populations, so every
    # proper subset has like weight 1/2 at both +/- pi/2 test settings.
    halfp=heat_from_moments(u,F(1,2),F(-1,2))
    halfm=heat_from_moments(u,F(1,2),F(1,2))
    assert difference==[2*(b-a) for a,b in zip(halfm,halfp)]
    e,o,k=kalib(u)
    assert difference[2]-difference[0]==F(5,32)*k
    # Conditional sorting carrier overlaps from direct computational words.
    m00,m11=u**4,u**4
    m01,m10=(1-u)**4,(1-u)**4
    assert (m00+m01+m10+m11)/2==e and (m00-m01-m10+m11)/2==o
    return {"u":str(u),"cal_equal_minus_zero_plus":list(map(str,cal_equal)),
            "cal_opposite_minus_zero_plus":list(map(str,cal_opposite)),
            "true_probe_plus_minus_zero_plus":list(map(str,probe_plus)),
            "true_probe_minus_minus_zero_plus":list(map(str,probe_minus)),
            "pi_over_six_holdout_plus_and_minus":[list(map(str,z)) for z in (halfp,halfm)],
            "signed_mean_difference_in_gap":str(difference[2]-difference[0]),
            "relative_coherence":str(k),"sort_partner_conditional":str((1+k)/2),
            "opposite_local_parities_and_partner_all_ready":str((1+k)/4)}


def total_spin(terms, degree):
    weights=[]
    for j in range(degree+1):
        value=F(0)
        for k in range(j+1):
            c=(-1)**(j-k)*math.comb(j,k)*math.comb(j+k,k)
            for a,b,v in terms:
                integral=F(math.factorial(a+k)*math.factorial(b),math.factorial(a+b+k+1))
                value+=v*c*integral
        weights.append((2*j+1)*value)
    assert sum(weights)==1 and min(weights)>=0
    return weights


def reference_contracts():
    p={}
    for sig,tau in [(1,1),(-1,-1),(1,-1)]:
        p[sig,tau]=total_spin([(8,0,1),(0,8,sig*tau),(4,4,sig+tau)],8)
    a=total_spin([(4,0,1)],4)
    common=[(min(p[1,1][j],p[-1,-1][j]) if j%2==0 else p[1,-1][j])/2
            for j in range(9)]
    keep=[x/y for x,y in zip(common,a)]
    assert sum(common)==F(1147,1155) and min(keep)==F(23,42)
    return {"spin_probabilities":{"ee":list(map(str,p[1,1])),
             "oo":list(map(str,p[-1,-1])),"eo_or_oe":list(map(str,p[1,-1]))},
            "consumed_separate_physical_scalar_memory":str(sum(common)),
            "consumed_memory_cut_from_existing_16":str(sum(common[:7])),
            "return_same_reference_and_spinless_rest":str(min(keep)),
            "reference_return_sector_ratios":list(map(str,keep))}


def results():
    return {"figures_are_finite_model_predictions":True,
            "geometries":[one_geometry(u) for u in [F(1),F(3,4),F(1,2),F(0)]],
            "independent_isotropic_axes":{"mean_u8_and_complement_u8":"1/9",
                "relative_coherence":"0","opposite_parities_and_partner":"1/4"},
            "known_eight_leaf_reference":reference_contracts(),
            "independent_16_to_8_funding_probability":str(F(5,9)**2)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(results(),ensure_ascii=False,indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes()!=raw:
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
