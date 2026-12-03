"""Two physical cycles, a four-valued repair receipt, and coherent readout."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
I = np.eye(2,dtype=complex)
X = np.array([[0,1],[1,0]],dtype=complex)
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1.,-1.])
P = [I,X,Y,Z]

def adj(a):
    return a.conj().T

def equal(a,b):
    return bool(np.allclose(a,b,atol=1e-11,rtol=0))

def choi_dist(a,b):
    overlap=abs(np.trace(adj(a)@b)/len(a))
    return np.sqrt(max(0.,1.-min(1.,overlap)**2))

def rot(g,a):
    return np.cos(a/2)*np.eye(len(g))-1j*np.sin(a/2)*g

def r(x):
    return round(float(x),9)

def compute():
    s=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    reps=[I,X,Z,Z@X]
    n=np.asarray(s["generic_axis_numerator"])
    n=n/np.linalg.norm(n)
    l=rot(n[0]*X+n[1]*Y+n[2]*Z,np.pi/3)
    L=np.kron(l,I)
    e=np.eye(4)
    edges={tuple(p):e for p in s["tree"]}
    moves={"X":X,"Z":Z}
    for u,v,k in s["other_edges"]:
        edges[u,v]=np.kron(moves[k],I)
    edges.update({(v,u):adj(g) for (u,v),g in list(edges.items())})
    def path(labels):
        g=e
        for u,v in zip(labels,labels[1:]):
            g=edges[u,v]@g
        return g
    H=[path(["t","u","v","t"]),path(["t","r","w","t"])]
    actions=[adj(np.kron(g,I))@L@np.kron(g,I) for g in reps]
    D=[[r(choi_dist(x,y)) if i!=j else 0. for j,y in enumerate(actions)] for i,x in enumerate(actions)]
    T0=np.kron(I,rot((X+Z)/np.sqrt(2),.69))
    T1=np.kron(Y,rot(Y,.87))
    count=0
    for k in range(s["max_tested_word_length"]+1):
        for w in itertools.product((0,1),repeat=k):
            g=e
            for j in w:
                g=H[j]@g
            a=w.count(0)%2
            b=w.count(1)%2
            h=np.kron(reps[a+2*b],I)
            assert equal(adj(g)@T0@g,T0)
            assert equal(adj(g)@T1@g,(-1)**(a+b)*T1)
            assert equal(adj(g)@(h@L@adj(h))@g,L)
            assert equal(adj(g)@L@g,actions[a+2*b])
            count+=1
    # Single chord is blind to an arbitrary rotation about its own axis.
    A=np.kron(rot(X,np.pi/3),I)
    one_chord=[r(choi_dist(A,adj(g)@A@g)) if not equal(A,adj(g)@A@g) else 0 for g in H]
    term=np.kron(Z,I)
    returned=adj(H[0])@term@H[0]
    control_plus=abs(1+np.trace(adj(term)@returned)/4)**2/4
    # A public path receipt with overlap s leaves only s of the fringe.
    overlap=.6
    # A length example with one underlying small uncalibrated rotation
    # and a sign-flipping pulse. The real observable is the Choi trace distance.
    beta=np.pi/20
    g=rot(Z,beta)
    accum=[]
    for k in (1,2,5,10):
        h=np.linalg.matrix_power(g,k)
        accum.append({"k":k,"distance":r(choi_dist(X,adj(h)@X@h)),"word_bound":r(min(1.,k*np.sin(beta)))})
    assert min(D[i][j] for i in range(4) for j in range(i))>.57
    assert equal(adj(H[0])@term@H[0],-term)
    assert equal(H[0]@H[1],-H[1]@H[0])
    return {"round":2681,"fundamental_loop_count":len(edges)//2-len(s["vertices"])+1,
            "words_checked_including_empty":count,"generic_rotation_choi_distances":D,
            "minimum_repair_labels":4,"two_reversible_parity_bits_suffice":True,
            "single_loop_X_then_Z_holdout":one_chord,
            "resolved_route_old_partner_channel_error":0,
            "coherent_route_control_plus_probability_for_Z":r(control_plus),
            "coherent_route_plus_after_erasing_known_sign":1,
            "route_record_overlap":overlap,"plus_after_sign_correction_if_copy_stays":(1+overlap)/2,
            "unbounded_walk_error_example":accum}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=compute()
    text=json.dumps(result,sort_keys=True,ensure_ascii=False,indent=2)+"\n"
    f=ROOT/"results.json"
    if args.check:
        if json.loads(f.read_text(encoding="utf8"))!=result:
            raise SystemExit("saved results disagree")
    else:
        f.write_text(text,encoding="utf8")
    print("2681 verified",hashlib.sha256(text.encode()).hexdigest()[:12])
