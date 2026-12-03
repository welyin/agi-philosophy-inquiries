"""Fixed-time two-magnon position holdout from the previously measured fronts."""
import argparse
from fractions import Fraction as Q
from math import factorial, lcm, comb, log, ceil
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/"inputs.json").read_bytes())


def geometry():
    length = CONFIG["prospective_open_sites"]
    states = [(i,j) for i in range(length) for j in range(i+1,length)]
    index = {state:n for n,state in enumerate(states)}
    neighbors, diagonal_twice, mask = [], [], []
    for i,j in states:
        neighbors.append([index[p] for p in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if p in index])
        diagonal_twice.append(2*int(j==i+1)+int(i==0)+int(j==length-1))
        mask.append(int(j-i==2 and i>=1 and j+1<length)-int(j-i==4))
    return states,index,neighbors,diagonal_twice,mask


STATES,INDEX,ADJ,D2,MASK = geometry()


def evolution(x,y):
    # -t H/hbar = x adjacency + y D, after a common energy subtraction.
    order = CONFIG["taylor_order"]
    den=lcm(x.denominator,(y/2).denominator)
    hopping=int(x*den)
    diag=[int(y/2*den)*d for d in D2]
    normden=factorial(order)*den**order
    scale=normden
    v=[0]*len(STATES)
    v[INDEX[tuple(CONFIG["initial_sites_zero_based"])]]=1
    re,im=[0]*len(v),[0]*len(v)
    for n in range(order+1):
        vec = re if n%2==0 else im
        sign_scale=scale if n%4<2 else -scale
        for i,k in enumerate(v):
            vec[i]+=sign_scale*k
        if n<order:
            v=[diag[i]*a+hopping*sum(v[j] for j in ADJ[i]) for i,a in enumerate(v)]
            scale//=den*(n+1)
    weights=[a*a+b*b for a,b in zip(re,im)]
    den2=normden**2
    return weights,den2


def error(x,y):
    n=CONFIG["taylor_order"]+1
    eta=(4*abs(x)+Q(3,2)*abs(y))**n/factorial(n)
    return 2*eta+eta*eta


def score(weights,den):
    return Q(sum(w*m for w,m in zip(weights,MASK)),den)


def center_values(x,y):
    weights,den=evolution(x,y)
    bysep={str(d):float(Q(sum(v for v,(i,j) in zip(weights,STATES) if j-i==d),den))
           for d in range(1,6)}
    # Alternative Hamiltonian interchanges matched d=2 and d=4 site pairs.
    swapped=list(weights)
    for i,j in STATES:
        if j-i==4:
            a,b=INDEX[i,j],INDEX[i+1,j-1]
            swapped[a],swapped[b]=swapped[b],swapped[a]
    assert score(swapped,den)==-score(weights,den)
    assert all(a==b for (i,j),a,b in zip(STATES,weights,swapped) if j-i==1 or j-i>=5)
    assert abs(Q(sum(weights),den)-1)<=error(x,y)
    return {"all_d_probabilities_first_five":bysep,"signed_matched_2_minus_4":float(score(weights,den)),
            "same_readout_competitor":float(score(swapped,den)),"trunc_probability_bound":float(error(x,y))}


def certified_box(xlo,xhi,ylo,yhi):
    nx,ny=CONFIG["grid_intervals"]
    dx,dy=(xhi-xlo)/nx,(yhi-ylo)/ny
    low,high=Q(1),Q(-1)
    for i in range(nx+1):
        for j in range(ny+1):
            weights,den=evolution(xlo+i*dx,ylo+j*dy)
            val=score(weights,den)
            low,high=min(low,val),max(high,val)
    # Remove an irrelevant multiple of I from the diagonal difference.
    cover=4*dx+Q(3,4)*dy+error(xhi,yhi)
    return low-cover,high+cover,cover


def calculate():
    obs=CONFIG["front_speed_sites_per_s"]
    f,b=Q(obs["free"]),Q(obs["bound"])
    flo,fhi=f-obs["free_printed_error"],f+obs["free_printed_error"]
    blo,bhi=b-obs["bound_stat_error"],b+obs["bound_stat_error"]+obs["bound_positive_systematic"]
    tau=Q(CONFIG["holdout_time_ms"],1000)
    x=f*tau/2
    y=f*f*tau/(2*b)
    low,high,cover=certified_box(flo*tau/2,fhi*tau/2,flo**2*tau/(2*bhi),fhi**2*tau/(2*blo))
    good=Q(CONFIG["example_good_fraction_numerator"],CONFIG["example_good_fraction_denominator"])
    margin=good*low-(1-good)
    assert 0<margin<low
    model=Q(CONFIG["microscopic_exchange_per_hbar_per_second"])
    delta=Q(str(CONFIG["microscopic_anisotropy"]))
    # The angular average of cos^(2n)(K/2) is the central binomial moment.
    moment=lambda n: Q(comb(2*n,n),4**n)
    late=[moment(n)-2*moment(n+1)+moment(n+2) for n in range(4)]
    assert sum(late)<Q(1,2) and late[0]==Q(3,8)
    return {
       "fitted_delta_central":float(f/(2*b)),
       "rectangle_delta":[float(flo/(2*bhi)),float(fhi/(2*blo))],
       "prob_d_at_least_2_in_K_pi_over_2_pure_bound":{"speed_central":float(2*(b/f)**2),
           "speed_rectangle":[float(2*(blo/fhi)**2),float(2*(bhi/flo)**2)],
           "scattering_length_calibration":float(1/(2*delta**2))},
       "finite_open_chain_20ms":{"from_fronts":center_values(x,y),
           "from_lattice_and_scattering":center_values(model*tau/2,model*delta*tau),
           "signed_difference_outer_box":[float(low),float(high)],"grid_lipschitz_and_taylor_cover":float(cover),
           "max_bad_fraction_for_positive":float(low/(1+low)),
           "if_classical_good_fraction_0p86_signed_lower":float(margin),
           "iid_N_good_mixture_single_hypothesis_Hoeffding_0p05":ceil(2*log(20)/float(margin)**2)},
       "late_infinite_isotropic_unconditional_prob_d_1_to_4":[float(v) for v in late]}


def clean(x):
    if isinstance(x,float):
        return float(format(x,'.11g'))
    if isinstance(x,(tuple,list)):
        return [clean(v) for v in x]
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    return x


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=clean(calculate())
    if p.parse_args().check:
        assert data==json.loads((HERE/"results.json").read_bytes())
        print("2208 verified full two-spin exchange dynamics, geometry holdout, and uniform error box")
    else:
        print(json.dumps(data,indent=2,sort_keys=True))
