"""Release the true compensator on the equilibrated flux ladder and compare pair motion to one-body calibration."""
import argparse
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 6
T = 4.5
J = 64
SIGMA = 32
INDEX = lambda x,y: N*x+y


def rounded(x):
    return round(float(x),10)


def mobility(field):
    return 1 + np.minimum(np.abs(field),2)


def build(background, phi=0.0, from_single=False):
    b = np.array(background)
    cut = np.arange(N-1)
    pos = (mobility(b)+mobility(b-1))/2
    neg = (mobility(b)+mobility(b+1))/2
    vp = np.r_[0,np.cumsum(((b-1)**2-b**2)*SIGMA/J)]
    vn = np.r_[0,np.cumsum(((b+1)**2-b**2)*SIGMA/J)]
    h = np.zeros((N*N,N*N),complex)
    def put(i,j,value):
        h[j,i] = value
        h[i,j] = np.conj(value)
    for x in range(N):
        for y in range(N):
            idx = INDEX(x,y)
            field = b - (cut<x).astype(int) + (cut<y).astype(int)
            if from_single:
                diag = vp[x]-vp[y] if x>=y else vn[y]-vn[x]
            else:
                diag = np.sum(field**2-b**2)*SIGMA/J
            h[idx,idx] = diag
            if x<N-1:
                if from_single:
                    amp = pos[x] if y<=x else neg[x]
                else:
                    v = field[x]
                    amp = (mobility(v)+mobility(v-1))/2
                # An additional physical, occupation-controlled hop, invisible on both original axes.
                extra = np.exp(1j*phi) if x==0 and y==1 else 1
                put(idx,INDEX(x+1,y),amp*extra)
            if y<N-1:
                if from_single:
                    amp = neg[y] if x<=y else pos[y]
                else:
                    v = field[y]
                    amp = (mobility(v)+mobility(v+1))/2
                put(idx,INDEX(x,y+1),amp)
    return h


def propagation(h,time):
    eig,v = np.linalg.eigh(h)
    psi = v @ (np.exp(-1j*time*eig)*v[0,:].conj())
    probs = (abs(psi)**2).reshape(N,N)
    assert abs(probs.sum()-1)<1e-12
    return {"opposite_end_together":float(probs[-1,-1]),
            "same_site":float(np.trace(probs)),
            "both_beyond_middle":float(probs[3:,3:].sum()),
            "average_separation_in_pitches":float(np.sum(probs*np.abs(np.subtract.outer(np.arange(N),np.arange(N)))))}


def face_count(m):
    faces = [(i,j) for i in range(m) for j in range(m)]
    near = [f for f in faces if abs(f[0]-f[1])<=1]
    dirs = []
    for i in range(m):
        for t in (i,i+1):
            if t==0: # pinned compensator / pinned positive axes are fully calibrated
                continue
            dirs.extend([("positive",i,t),("negative",i,t)])
    def phase_derivative(face,setting):
        i,j = face
        species,bond,other = setting
        if species=="positive":
            return int(i==bond)*(int(j==other)-int(j+1==other))
        return int(j==bond)*(int(i+1==other)-int(i==other))
    mat=np.array([[phase_derivative(f,d) for d in dirs] for f in faces],int)
    assert all(not mat[k].any() for k,f in enumerate(faces) if f not in near)
    sub=mat[[faces.index(f) for f in near]]
    graph={i:[] for i in range(-1,len(near))}
    for col in range(len(dirs)):
        loc=np.flatnonzero(sub[:,col])
        if len(loc)==1:
            u,v=int(loc[0]),-1
        elif len(loc)==2:
            u,v=map(int,loc)
            assert sub[u,col]==-sub[v,col]
        else:
            raise AssertionError("local phase incidence expected")
        graph[u].append((v,col))
        graph[v].append((u,col))
    visited={-1}
    queue=deque([-1])
    tree=[]
    while queue:
        u=queue.popleft()
        for v,col in graph[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)
                tree.append(col)
    assert len(tree)==len(near)==3*m-2
    # A spanning tree incidence with its root row removed has determinant +/-1 exactly.
    determinant=round(np.linalg.det(sub[:,tree]))
    assert abs(determinant)==1
    return {"all_square_phases":len(faces),"disjoint_zero":len(faces)-len(near),
            "remaining_if_only_endpoint_control":len(near),"tree_det":determinant,
            "independent_local_controls":[list(dirs[k]) for k in tree]}


def run():
    old=json.loads((HERE.parent/"../archive_2561_2595/2595/results.json").read_text(encoding="utf-8"))["rows"]
    old=sorted(old,key=lambda row:row["successful_step_heat_debit_Delta"])
    beta=math.log(2)
    weights=np.array([math.exp(-beta*row["successful_step_heat_debit_Delta"]) for row in old])
    weights/=weights.sum()
    output=[]
    mixture={}
    for row,weight in zip(old,weights):
        b=row["bottom_signed_field"]
        data={}
        for label,phi in (("shared_link",0.),("local_phase_pi",math.pi)):
            h=build(b,phi)
            assert np.allclose(h,build(b,phi,from_single=True))
            report=propagation(h,T)
            for key,value in report.items():
                mixture[(label,key)]=mixture.get((label,key),0.)+weight*value
            data[label]={key:rounded(v) for key,v in report.items()}
            short=abs((h@h)[INDEX(1,1),0])**2/4
            data[label]["co_translation_t4_coefficient"]=rounded(short)
            assert abs(short- (81/16 if label=="shared_link" else 0))<1e-12
        output.append({"upper":row["upper_occupation"],"bottom":b,"weight":rounded(weight),"predictions":data})
    mixed={l:{k:rounded(v) for (lab,k),v in mixture.items() if lab==l} for l in ("shared_link","local_phase_pi")}
    assert abs(mixed["shared_link"]["opposite_end_together"]-mixed["local_phase_pi"]["opposite_end_together"])>1e-5
    assert abs(mixed["shared_link"]["same_site"]-mixed["local_phase_pi"]["same_site"])>1e-4
    counts={str(m+1):face_count(m) for m in (2,3,5,8)}
    return {"time_hbar_over_J":T,"J_in_Delta":J,"unit_flux_energy_at_stretched_detent_in_Delta":SIGMA,
            "conditional_sources":output,"unconditional_thermal_launches":mixed,
            "phase_counts_by_number_of_sites":counts,
            "certificate_scope":"position-basis preparations and readout, known nonzero calibrated hopping magnitudes, no additional direct pair hops, complete source and trap contributions accounted"}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=run()
    body=json.dumps(result,sort_keys=True,indent=2)+"\n"
    out=HERE/"results.json"
    if args.check:
        if json.loads(out.read_text(encoding="utf-8"))!=result:
            raise SystemExit("2604 original-material pair prediction changed")
    else:
        out.write_text(body,encoding="utf-8")
    print("2604 primary",hashlib.sha256(body.encode()).hexdigest()[:12])
