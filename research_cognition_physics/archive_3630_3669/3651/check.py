"""Finite-momentum pump force and an untruncated finite-number pump."""
import os
for backend in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[backend] = "1"
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
band = json.loads((HERE/C["band_reference"]).read_text(encoding="utf-8"))[-1]["root"]
THETA = band["angle"]
HEAVY, LIGHT = band["masses"]
P = np.pi*C["carrier_momentum_over_pi"]
PHI = C["pump_grating_phase"]
HOPS = {1:math.cos(THETA), 3:-math.sin(THETA)}
JB_N0 = json.loads((HERE/C["pump_reference"]).read_text(encoding="utf-8"))["pump_hopping_times_n0"]


def f(p):
    return sum(2*w*np.sin(r*p) for r,w in HOPS.items())


def wave(n,p,m):
    """Unfold |p> and |p+pi>; the even-site amplitude fixes the port phase."""
    j = np.arange(n)
    angle = .5*np.arctan2(f(p),m)
    u,v = math.cos(angle),math.sin(angle)
    return np.exp(1j*p*j)*((u+v)+(u-v)*(-1.)**j)/math.sqrt(2*n)


def clamped(m):
    n = C["clamped_sites"]
    x,t = C["clamped_X"],C["clamped_hold"]
    j = np.arange(n)
    c = np.cos(2*P*j+PHI)
    parity = (-1.)**j
    hop = np.zeros((n,n),complex)
    for r,w in HOPS.items():
        hop[j,(j+r)%n] = -1j*w
        hop[j,(j-r)%n] = 1j*w
    right,left = wave(n,P,m),wave(n,-P,m)
    e = math.hypot(m,f(P))
    S = np.column_stack((right,left))
    assert np.max(abs((hop+np.diag(m*parity))@S-e*S))<3e-14
    dH = (c[:,None]+c[None,:])*hop+np.diag(m*parity*c)
    value = np.vdot(left,dH@right)
    assert abs(value-m*np.exp(-1j*PHI)/2)<1e-13
    profile = np.cos(x/math.sqrt(2))+math.sqrt(2)*np.sin(x/math.sqrt(2))*c
    assert abs(np.mean(profile**2)-1)<1e-14
    ham = profile[:,None]*hop*profile[None,:]+np.diag(m*parity*profile)
    eig,basis = np.linalg.eigh(ham)
    out = {}
    for sign in (1,-1):
        state = (right+np.exp(1j*(sign*np.pi/2-PHI))*left)/math.sqrt(2)
        final = basis@(np.exp(-1j*t*eig)*(basis.conj().T@state))
        out[str(sign)] = float(abs(np.vdot(left, final))**2)
    # Positive scalar comparator: use the same complete hopping symbol and both endpoints.
    rootsq = (np.diag(2*m*m*c)+ (c[:,None]+c[None,:])*(hop@hop)
              +2*hop@(c[:,None]*hop))
    plane = np.exp(1j*P*j)/math.sqrt(n)
    kg = np.vdot(plane.conj(),rootsq@plane)/(2*e)
    assert abs(kg-np.exp(-1j*PHI)*m*m/(2*e))<2e-13
    return dict(rest=m,energy=e,demodulated_reverse_vertex=float((2*value*np.exp(1j*PHI)).real),
                scalar_same_uniform_spectra_vertex=m*m/e,
                forward_logN_vertex=(m*m+2*f(P)**2)/e,
                signed_standing_force_at_zero=-m/2,
                left_positive_probabilities_at_finite_X=out,
                finite_X_probability_difference=out["1"]-out["-1"],
                first_resonant_pair_approximation=-math.sin(x*m*t))


def compositions(total,ports):
    for cuts in itertools.combinations(range(total+ports-1),ports-1):
        edges = (-1,)+cuts+(total+ports-1,)
        yield tuple(y-x-1 for x,y in zip(edges,edges[1:]))


class Sparse:
    def __init__(self,size,entries):
        r,c,v=zip(*entries)
        order=np.argsort(r)
        rows=np.asarray(r)[order]
        self.rows, self.offset = np.unique(rows,return_index=True)
        self.cols=np.asarray(c)[order]
        self.values=np.asarray(v,complex)[order]
        self.size=size
        self.norm_bound=float(max(np.add.reduceat(np.abs(self.values),self.offset)))

    def apply(self,state):
        out=np.zeros(self.size,complex)
        out[self.rows]=np.add.reduceat(self.values*state[self.cols],self.offset)
        return out


def quantum(m):
    n,M = C["quantum_ring_sites"],C["quantum_total_pump_plus_high_role"]
    n0=M/n
    levels=[list(compositions(M-r,n)) for r in (0,1)]
    starts=[0,len(levels[0])*n]
    indices=[{u:i for i,u in enumerate(sector)} for sector in levels]
    def index(r,j,u):
        return starts[r]+n*indices[r][u]+j
    dim = n*sum(map(len,levels))
    energies=[]
    bare_pump=[]
    pointer=[]
    high_indicator=np.zeros(dim)
    right=np.zeros(dim,complex)
    left=np.zeros(dim,complex)
    cosines=np.cos(2*P*np.arange(n)+PHI)
    carrier=[wave(n,p,m) for p in (P,-P)]
    for r,sector in enumerate(levels):
        for nums in sector:
            amp=math.sqrt(math.factorial(M-r)/(math.prod(map(math.factorial,nums))*n**(M-r)))
            for j in range(n):
                col=index(r,j,nums)
                high_indicator[col]=r
                right[col],left[col]=[v[j]*amp/math.sqrt(2) for v in carrier]
                for src,count in enumerate(nums):
                    if not count:
                        continue
                    for dest in range(n):
                        if dest==src:
                            continue
                        moved=list(nums)
                        moved[src]-=1
                        moved[dest]+=1
                        occ=math.sqrt(count*moved[dest])
                        new=tuple(moved)
                        row=index(r,j,new)
                        coeff=(cosines[src]-cosines[dest])/(1j*n)
                        if abs(coeff)>1e-15:
                            pointer.append((row,col,coeff*occ))
                        if (dest-src)%n in (1,n-1):
                            pump_hop=(row,col,-JB_N0*occ/n0)
                            energies.append(pump_hop)
                            bare_pump.append(pump_hop)
                        if src==j:
                            for step,w in HOPS.items():
                                for sign in (1,-1):
                                    end=j+sign*step
                                    if end%n == dest:
                                        boundary=1 if 0<=end<n else -1
                                        energies.append((index(r,dest,new),col,
                                                         1j*sign*w*boundary*occ/n0))
                if r==0 and nums[j]:
                    moved=list(nums)
                    moved[j]-=1
                    row=index(1,j,tuple(moved))
                    element=m*(-1)**j*math.sqrt(nums[j]/n0)
                    energies.extend([(row,col,element),(col,row,element)])
    h=Sparse(dim,energies)
    hb=Sparse(dim,bare_pump)
    px=Sparse(dim,pointer)
    results=[]
    max_error=0.
    for sign in (1,-1):
        state=(right+sign*np.exp(-1j*PHI)*left)/math.sqrt(2)
        p_initial=np.vdot(state,px.apply(state)).real
        rate=-2*np.vdot(h.apply(state),px.apply(state)).imag
        assert abs(rate+sign*m/2)<2e-13
        energy=np.vdot(state,h.apply(state)).real
        pump_energy=np.vdot(state,hb.apply(state)).real
        high_initial=np.sum(high_indicator*abs(state)**2)
        means=[]
        variances=[]
        ledgers=[]
        previous=0.
        for t in C["quantum_hold_times"]:
            dt=t-previous
            steps=max(1,math.ceil(h.norm_bound*dt))
            for _ in range(steps):
                term=state.copy()
                updated=term.copy()
                for k in range(1,17):
                    term=(-1j*dt/(steps*k))*h.apply(term)
                    updated+=term
                state=updated
            err=steps*(h.norm_bound*dt/steps)**17/math.factorial(17)
            max_error+=err
            assert abs(np.vdot(state,state)-1)<1e-12
            assert abs(np.vdot(state,h.apply(state)).real-energy)<1e-12
            measured=px.apply(state)
            mean=float(np.vdot(state,measured).real)
            means.append(mean-float(p_initial))
            variances.append(float(np.vdot(measured,measured).real-mean**2))
            bare_change=float(np.vdot(state,hb.apply(state)).real-pump_energy)
            high_change=float(np.sum(high_indicator*abs(state)**2)-high_initial)
            excess=bare_change-2*(JB_N0/n0)*high_change
            assert excess>=-1e-12
            ledgers.append(dict(bare_pump_energy_change=bare_change,
                                excitation_energy_above_instant_pump_bottom=excess,
                                upper_role_occupation_change=high_change))
            previous=t
        results.append(dict(standing_sign=sign,dP_dt=float(rate),net_pointer=means,
                            pointer_variance=variances,energy_and_number_changes=ledgers))
    differences=[(a-b)/2 for a,b in zip(results[0]["net_pointer"],results[1]["net_pointer"])]
    shots=[math.ceil(5*(v+w)/delta**2) for v,w,delta in zip(results[0]["pointer_variance"],
            results[1]["pointer_variance"],differences)]
    return dict(dimension=dim,absolute_state_evolution_error_bound=max_error,
                standing_preparations=results,half_difference=differences,
                independent_shots_each_for_95pct_sign_chebyshev=shots)


def compute():
    light,heavy = clamped(LIGHT),clamped(HEAVY)
    ratio=HEAVY/LIGHT
    scalar_ratio=heavy["scalar_same_uniform_spectra_vertex"]/light["scalar_same_uniform_spectra_vertex"]
    return dict(theta=THETA,carrier_f=float(f(P)),material_light=light,material_heavy=heavy,
                heavy_to_light_reverse_ratio=ratio,scalar_reverse_ratio=scalar_ratio,
                scalar_heavy_after_light_gain_fit=LIGHT*scalar_ratio,
                finite_quantum_pump=dict(light=quantum(LIGHT),heavy=quantum(HEAVY)))


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.12g}") if isinstance(x,float) else x


if __name__=="__main__":
    result=rounded(compute())
    path=HERE/"results.json"
    if "--check" in sys.argv:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3651 results mismatch")
        print("3651 verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
