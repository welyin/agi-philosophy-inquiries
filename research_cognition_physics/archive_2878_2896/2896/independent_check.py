"""Co-propagated local canonical mode and eight-number-state bounds after heat routing."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def h(x):
    if x<=0 or x>=1:
        return 0.
    return -x*math.log(x)-(1-x)*math.log1p(-x)


def entropy(matrix):
    vals=np.linalg.eigvalsh(matrix)
    assert vals.min()>-1e-14
    return sum(-v*math.log(v) for v in vals if v>0)


def fock(N,u,size):
    c=1/(N+1)
    entries=np.empty((size,size))
    for k in range(size):
        for j in range(size):
            terms=(math.comb(k,r)*math.comb(j,r)*math.factorial(r)
                   *(1-c)**r*(c*u)**(k+j-2*r) for r in range(min(k,j)+1))
            entries[k,j]=sum(terms)*c*math.exp(-c*u*u)/math.sqrt(math.factorial(k)*math.factorial(j))
    parity=(-1.)**np.arange(size)
    return entries, entries*parity[:,None]*parity[None,:]


def calculate():
    T=8.
    ly,lz,w,eta,length=128.,16.,2.,.3,6.
    ycut,zcut=1024,2048
    j=np.arange(zcut+1)
    n=np.arange(1,ycut+1,2)
    K=2*math.pi*n/ly
    ky=np.hypot(1.,K)
    kz=j*2*math.pi/lz
    py=4*np.sinc(n*w/ly)**8/((151/315)*ly/w)
    d=length/lz
    pz=2*(d*np.sinc(j*length/lz)*np.sinc(j*eta/lz)**4)**2
    pz[0]/=2
    G=pz.sum()
    zprime=pz@(kz*kz)
    H=[]; U=[]
    for modes in np.array_split(ky,16):
        om=np.hypot(modes[:,None],kz)
        H.extend(om@pz)
        U.extend((1/om)@pz)
    H,U=np.array(H),np.array(U)
    cs,sn=np.cos(ky*T),np.sin(ky*T)
    R=py@(cs**2*U+(sn/ky)**2*H)/(2*G)
    A=py@((ky*sn)**2*U+cs**2*H)/(2*G)
    C=py@(cs*sn*(ky*U-H/ky))/(2*G)
    symplectic=math.sqrt(R*A-C*C)
    alpha=d*math.sqrt(R/(8*G*symplectic))
    dark=math.exp(-2*G*A)
    score=dark*math.sin(d)
    # Tail for any un-normalized covariance: integrand bounded by full frequency.
    Yconst=4*(ly/(math.pi*w))**8/((151/315)*ly/w)
    yt=Yconst/(7*ycut**7)
    ykt=Yconst*(2*math.pi/ly)/(6*ycut**6)
    zconst=2*d**2*(lz/(math.pi*length))**2*(lz/(math.pi*eta))**8
    zt=zconst/(9*zcut**9)
    zkt=zconst*(2*math.pi/lz)/(8*zcut**8)
    K2=210/(151*w*w)
    omtail=yt*(1+math.sqrt(d*2/(eta*lz)))+ykt+zt*(1+math.sqrt(K2))+zkt
    errG=zt+1e-11
    err=((omtail/2+1e-11)+max(R,A,abs(C))*errG)/(G-errG)
    bounds=[math.sqrt((R-err)*(A-err)-(abs(C)+err)**2),
            math.sqrt((R+err)*(A+err)-max(0,abs(C)-err)**2)]
    alos=d*math.sqrt((R-err)/(8*(G+errG)*bounds[1]))
    ahis=d*math.sqrt((R+err)/(8*(G-errG)*bounds[0]))
    trace_error=max(symplectic-bounds[0],bounds[1]-symplectic)+math.sqrt(2*bounds[1])*max(alpha-alos,ahis-alpha)
    loaded=max(r["windows"]["8"]["vacuum_blind_scalar_control_half_trace_upper"]
               for r in read("../2893/results.json")["models"].values())
    eps=trace_error+loaded
    plus,minus=fock(symplectic-.5,alpha,8)
    avg=(plus+minus)/2
    tail=max(0,1-np.trace(plus))+2e-13
    bins=np.array([-1,0,1])
    def local_interval(py,post,dim):
        low=entropy(avg)-sum(p*entropy(((1+m)*plus+(1-m)*minus)/2) for p,m in zip(py,post))
        ce=eps*math.log(dim)+(1+eps)*h(eps/(1+eps))+5e-11
        return [low-ce,low+h(tail)+tail*math.log(dim)+ce]
    nu0=(py@(1/(2*ky)))
    ov=math.exp(-nu0/2)
    total_h=h((1-ov)/2)
    menus={}
    for name,r in read("../2888/results.json")["cases"].items():
        trit=np.array(r["high_prob_release_idle_absorb"])
        post=np.sign(bins[:,None]-bins)@trit
        # Direct conditional joint distribution, keeping idle transfers.
        joint=trit[:,None]*(1+score*post[:,None]*np.array([-1,1]))/2
        info=float(np.sum(joint*np.log(joint/(trit[:,None]*.5))))
        cov=float(3.2*(bins @ joint @ np.array([-1,1])))
        pure_upper=total_h-sum(p*h((1-math.sqrt(ov**2+(1-ov**2)*s**2))/2) for p,s in zip(trit,post))
        local=local_interval(trit,post,3)
        assert info<local[0]<local[1]<pure_upper
        menus[name]=dict(heat_trit_and_Y=joint.tolist(),information_in_one_pointer=info,
                         heat_field_covariance=cov,single_mode_heat_Holevo_bounds=local,
                         global_heat_Holevo_upper=pure_upper+1e-10)
    cost=(G*(1+K2)+zprime*(py@(cs*cs)))/2
    return dict(canonical_qp_variances_cov=[R,A,C],profile_norm_squared=G,frequency_tail=omtail,
                symplectic_eigenvalue=symplectic,displacement_amplitude=alpha,
                comparison_trace_error=eps,discarded_number_probability=tail,
                local_sign_Holevo_bounds=local_interval([.5,.5],[1,-1],2),
                global_sign_Holevo_upper=total_h+1e-10,one_tag_Y_amplitude=score,
                added_mean_read_work=cost,conservative_work_upper=((1+K2)*d+2/(eta*lz))/2,
                read_drive_baseline_upper=4*read("../2882/results.json")["negative_drive_square_completion_bound"]*d,
                menus=menus)


def verify(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(verify(a[k],b[k]) for k in a)
    return np.allclose(a,b,rtol=1e-10,atol=2e-14)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=calculate()
    path=HERE/"independent_results.json"
    if p.parse_args().check:
        assert verify(data,read("independent_results.json"))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("2896 transported canonical covariance, Fock entropy intervals, heat scores and work PASS")
