"""Same 27 local cells, with or without a retained pump-position record."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
MOMENTA=list(itertools.product((-1,0,1),repeat=3))
ZERO=(0,0,0)
X=(1,0,0)
MX=(-1,0,0)
N=len(MOMENTA)
G=1/100000
STEP=math.sqrt(2)-1
TIME=math.pi/(2*G)


def close(x,y,atol=3e-9):
    np.testing.assert_allclose(x,y,atol=atol,rtol=0)


def total(k,p):
    return tuple((a+b+1)%3-1 for a,b in zip(k,p))


def first_shell(q):
    return sum(v!=0 for v in q)


def diffraction(K):
    pairs=[(q,p) for q,p in itertools.combinations_with_replacement(MOMENTA,2)
           if total(q,p)==K]
    assert len(pairs)==14
    h=np.zeros((2+len(pairs),2+len(pairs)),complex)
    edges=np.exp(2j*np.pi/3*np.array([-1,0,1]))-1
    values={}
    for i,(q,p) in enumerate(pairs,start=2):
        h[i,i]=STEP*(first_shell(q)+first_shell(p)-2)
        mult=math.sqrt(2) if q==p else 2
        values[(q,p)]=[]
        for a in range(2):
            h[i,a]=G*mult*edges[q[a]+1]*edges[p[a]+1]/6
            h[a,i]=h[i,a].conj()
            values[(q,p)].append(abs(h[i,a])/G)
    # Remove the shared energy of the two charge-two pump states before
    # diagonalization; this contributes only one global phase.
    eig,modes=np.linalg.eigh(h)
    # In a tiny nearly degenerate block track norm, energy and initial column.
    state=modes@(np.exp(-1j*eig*TIME)*modes[0].conj())
    close(np.vdot(state,state),1)
    close(np.vdot(state,h@state),0)
    out={"opposite_x":0.,"coprop_x":0.,"all_first_shell":0.,"all_converted":0.,
         "net_crystal_nonzero":0.,"n_plus_x":0.,"n_minus_x":0.}
    for i,(q,p) in enumerate(pairs,start=2):
        prob=float(abs(state[i])**2)
        first=first_shell(q)==first_shell(p)==1
        out["all_converted"]+=prob
        out["all_first_shell"]+=prob*first
        out["opposite_x"]+=prob*({q,p}=={X,MX})
        out["coprop_x"]+=prob*(q==p and q in (X,MX))
        out["net_crystal_nonzero"]+=prob*(K!=ZERO)
        out["n_plus_x"]+=prob*((q==X)+(p==X))
        out["n_minus_x"]+=prob*((q==MX)+(p==MX))
    return out,values


def guess_ceiling(d):
    return (math.sqrt(d)+math.sqrt((N-1)*(1-d)))**2/N


def run():
    exact={}
    for K in MOMENTA:
        answer,elements=diffraction(K)
        exact[K]=answer
        if K==ZERO:
            close(elements[(MX,X)],[1,0])
        if K==MX:
            close(elements[(X,X)],[1/math.sqrt(2),0])
    full=exact[ZERO]
    marked={name:sum(rec[name] for rec in exact.values())/N for name in full}
    close(marked["opposite_x"],full["opposite_x"]/N)
    close(marked["n_plus_x"],marked["n_minus_x"])
    assert full["opposite_x"]>.99999 and marked["opposite_x"]<=1/N+1e-11
    h=math.sin(math.pi/(2*math.sqrt(2)))**2
    close(marked["coprop_x"],2*h/N,1e-6)
    g_examples={}
    for d in (1/N,.5,.9,1.):
        tags=np.full((N,N),math.sqrt((1-d)/(N-1)))
        np.fill_diagonal(tags,math.sqrt(d))
        state=tags/math.sqrt(N)
        p0=np.linalg.norm(state.sum(axis=0)/math.sqrt(N))**2
        close(p0,guess_ceiling(d))
        close(np.trace(state@state.T),1)
        g_examples[str(round(d,10))]=round(p0,10)
    clean=lambda row:{name:round(float(v),10) for name,v in row.items()}
    return {"pump_charge":2,"signal_charge":1,"two_species_pump_momenta":54,
            "two_particle_states":378,"opposite_resonant_element":G,
            "time_in_hbar_units":round(TIME,10),
            "no_old_record_excited_x":clean(full),
            "orthogonal_untouched_old_record_excited_x":clean(marked),
            "same_sign_fraction_within_selected_axis_shell_given_record":
                round(marked["coprop_x"]/(marked["opposite_x"]+marked["coprop_x"]),10),
            "material_1838_six_and_opposite_x_at_double_contact_lambda1":round(2/9*marked["opposite_x"],10),
            "any_site_guess_given_0p99_opposite_ceiling":round(guess_ceiling(.99),10),
            "zero_momentum_sharp_ceiling_vs_pguess":g_examples}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=HERE/"independent_results.json"
    data=run()
    if args.check:
        if json.loads(out.read_bytes())!=data:
            raise SystemExit("Finite pump diffraction receipt differs.")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("1839 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
