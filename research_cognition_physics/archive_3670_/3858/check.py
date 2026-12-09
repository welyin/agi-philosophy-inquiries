"""Force covariance from published distance sums, with all 89 accepted tilings."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
p=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def lags(array,count):
    width=array.shape[1]
    return np.array([np.sum(array[:,:width-r]*array[:,r:],axis=1) for r in range(count)])


def exact_rank(matrix):
    a=[[Fraction(int(v)) for v in row] for row in matrix]
    row=0
    for j in range(len(a[0])):
        pivot=next((i for i in range(row,len(a)) if a[i][j]),None)
        if pivot is None:
            continue
        a[row],a[pivot]=a[pivot],a[row]
        scale=a[row][j]
        for i in range(row+1,len(a)):
            coeff=a[i][j]/scale
            if coeff:
                a[i]=[x-coeff*y for x,y in zip(a[i],a[row])]
        row+=1
        if row==len(a):
            break
    return row


def verify_extrema(certs,matrix,rhs,goal,words,den=None):
    """Check two explicit nonnegative distributions and integer pointwise dual proofs."""
    out=[]
    for key,sign in (("min",1),("max",-1)):
        c=certs[key]
        frequency=np.array([c["counts"].get(w,0) for w in words],dtype=int)
        n=c.get("den",den)
        assert frequency.sum()==n and min(frequency)>=0
        assert np.allclose(matrix@frequency/n,rhs,rtol=0,atol=2e-12)
        dual2=np.array(c.get("twice_dual",c.get("dual_numer")),dtype=int)
        scale=c.get("dual_den",2)
        slack=scale*sign*goal-matrix.T@dual2
        assert min(slack)>=0 and np.dot(slack,frequency)==0
        out.append(float(goal@frequency/n))
    return np.array(out)


def recover(site,reported_sums):
    j=np.arange(1,11)
    mean_A=j@(site-1)
    mean_B=((-1)**j)@(site-1)/2
    rs=np.arange(1,9)
    c9=(reported_sums[0]+2*np.dot((-1)**rs,reported_sums[1:]))/2
    assert -1e-9<=c9<=1+1e-9
    c=np.r_[reported_sums,c9]
    assert abs(mean_A-(c[0]-10)/2)<1e-11
    va=(c[0]+2*sum(c[1:])-c[0]**2)/4
    r=np.arange(1,10)
    vb=-(((-1)**r)*r**2)@c[1:]-(5+mean_B)**2
    assert min(va,vb)>-1e-10
    return np.array([mean_A,mean_B,va,vb,c9])


def run():
    d=np.array([x for x in itertools.product((0,1),repeat=9)
                if not any(a*b for a,b in zip(x,x[1:]))])
    words=["".join(map(str,x)) for x in d]
    left,right=np.pad(d,((0,0),(0,1))),np.pad(d,((0,0),(1,0)))
    n=1+left-right
    charge=1-left-right
    holes=1-charge
    j=np.arange(1,11)
    A=-d.sum(axis=1)
    B=d@((-1)**j[:-1])
    assert len(d)==89 and np.array_equal((n-1)@j,A) and np.array_equal((n-1)@((-1)**j),2*B)
    assert np.all(charge@((-1)**j)==0) and np.all(charge@(j*(-1)**j)==5+B)
    corners=lags(charge,10)
    for i in range(len(d)):
        assert np.allclose(recover(n[i],corners[:9,i]),[A[i],B[i],0.,0.,corners[-1,i]])
    one=np.ones(len(d),dtype=int)
    positive=np.vstack([one,n.T,corners[:9]])
    negative=np.vstack([one,n.T,lags(holes[:,1:],9)])
    stats={}
    for name,mat in (("positive_ten",positive),("negative_last_nine",negative)):
        rank=exact_rank(mat)
        stats[name]={"rank":rank,"rank_after_adding_observable":{
            tag:exact_rank(np.vstack([mat,column])) for tag,column in
            [("A2",A**2),("B2",B**2),("AB",A*B),("A3",A**3),("B3",B**3)]}}
    records=[]
    heldout={}
    incompatible=[]
    for row,bg,t,den,ns,cs in p["positive"]:
        site=np.array(ns)/den
        sums=np.array(cs)/den
        mismatch=(site-1)@j-(sums[0]-10)/2
        witness=p["row_witnesses"].get(str(row))
        if witness is None:
            assert abs(mismatch)>1e-7
            incompatible.append({"row":row,"chi":bg,"t":t,"mean_A_density_minus_charge":mismatch})
            continue
        witness_den, entries=witness
        counts=np.zeros(len(d),dtype=int)
        for index,count in entries:
            counts[index]=count
        assert min(counts)>=0 and np.array_equal(positive@counts*den,np.r_[den,ns,cs]*witness_den)
        avA,avB,varA,varB,end_pair=recover(site,sums)
        records.append([bg,t,avA,avB,varA,varB,end_pair])
        if row==15:
            rhs=np.r_[1.,site,sums]
            cov=verify_extrema(p["certificate_row_15"],positive,rhs,A*B,words,den)-avA*avB
            (em,es),(mm,ms),(ratio,rs)=p["positive_Fig3_examples"][str(row)]
            assert np.allclose([em,mm,es,ms],[5+avB,5+avA,np.sqrt(varB/(den-1)),
                               np.sqrt(2*varA/(den-1))],atol=2e-13,rtol=0)
            assert abs(rs-ratio*np.hypot(es/em,ms/(np.sqrt(2)*mm)))<2e-13
            u,v=p["drive_increment_Hz"]
            var=u*u*varA+v*v*varB+2*u*v*cov
            heldout={"chi":bg,"t":t,"cov_AB":cov.tolist(),"joint_std_W_over_h_Hz":np.sqrt(var).tolist(),
                     "joint_mean_W_over_h_Hz":u*avA+v*avB,"counts_in_each_witness":den}
    row=p["negative_t2p4"]
    site=np.array(row["site"])
    g=np.array(row["Gr"])*(9-np.arange(9))
    rhs=np.r_[1.,site,g]
    avA=(site-1)@j
    avB=(site-1)@((-1)**j)/2
    neg={}
    for key,goal,offset in [("Asquared",A*A,avA**2),("Bsquared",B*B,avB**2),("AB",A*B,avA*avB)]:
        neg[key]=(verify_extrema(p["negative_second_moment_certificates"][key],negative,rhs,goal,words)
                  -offset).tolist()
    info=p["negative_SEM_conditional"]
    (em,es),(mm,ms),(ratio,rs)=info["fig4_d_e_f"]
    shot_options=[]
    # Only if d-table SEM is a usual independent equally-weighted sample SEM.
    n_max=int(1+neg["Asquared"][1]/es**2+1e-7)
    for N in range(23,n_max+1,23):
        sum_squares=N*(em**2+(N-1)*es**2)
        if abs(sum_squares-round(sum_squares))<1e-8:
            shot_options.append(N)
    assert shot_options==[23]
    assert abs(rs-ratio*np.hypot(es/em,ms/(mm*np.sqrt(2))))<1e-13
    extra=np.vstack([negative,A*A,holes[:,1:].sum(1)**2])
    moments=np.r_[rhs,em**2+22*es**2,4*(mm**2+22*ms**2/2)]
    sem_bounds={}
    for key,goal,offset in [("B2",B*B,avB**2),("AB",A*B,avA*avB)]:
        sem_bounds[key]=(verify_extrema(info["certificates"][key],extra,moments,goal,words)-offset).tolist()
    # Even/odd occupation parity across three mutually compatible edges. Everything of
    # degree at most two in occupations is identical; the integer-count histograms differ.
    parity=[]
    for bit in (0,1):
        chosen=[i for i,row in enumerate(d) if row[[1,3,5,6,7,8]].sum()==0 and row.sum()%2==bit]
        assert len(chosen)==4
        parity.append((n[chosen].mean(0),n[chosen].T@n[chosen],np.bincount(-A[chosen],minlength=4)))
    assert np.allclose(parity[0][0],parity[1][0]) and np.array_equal(parity[0][1],parity[1][1])
    return {"table_values":"published means conditional on selected shots; no inferred absolute shot counts",
            "operation":"diagonal pulse after freezing; fixed uniform-filling energy zero",
            "positive_table_columns":["chi/kappa","t*kappa/hbar","mean A","mean B","var A","var B","inferred end-pair C9"],
            "positive_table":records,"positive_joint_row_15":heldout,
            "incompatible_positive_table_rows":incompatible,
            "negative_row_15_means":[avA,avB],"negative_row_15_varA_varB_covAB_by_label":neg,
            "negative_additional_SEM_convention_N_options":shot_options,
            "negative_additional_SEM_convention_varA":22*es**2,
            "negative_additional_SEM_convention_varB_covAB_by_label":sem_bounds,
            "feature_ranks_on_89_physical_states":stats,
            "number_of_rows_with_B_equal_A_almost_surely":sum(abs(r[3]-r[2])<1e-10 for r in records),
            "higher_moment_counterexample_counts_vs_minus_A_even_odd":[x[-1].tolist() for x in parity]}


def check_source(directory):
    # Optional verification on original Zenodo books. Core normal entry point needs only NumPy.
    from openpyxl import load_workbook
    for name,digest in p["source_sha256"].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Wrong source edition: "+name)
    def sheets(fig):
        book=load_workbook(directory/f"data_Figure_{fig}.xlsx",data_only=True,read_only=True)
        try:
            return {ws.title:list(ws.values) for ws in book}
        finally:
            book.close()
    s2=sheets(2)
    for row,bg,t,den,ns,cs in p["positive"]:
        nrow=s2["Figure_2_a"][row-1]
        crow=s2["Figure_2_b"][row-1]
        assert t==nrow[0]==crow[0] and np.allclose(np.array(ns)/den,nrow[2:],rtol=0,atol=2e-13)
        assert np.allclose(np.array(cs)/den/(10-np.arange(9)),crow[2:],rtol=0,atol=2e-13)
    s3=sheets(3)
    for a,b,c in zip(s3["Figure_3_a"],s3["Figure_3_b"],s3["Figure_3_c"]):
        if isinstance(a[0],(float,int)):
            assert abs(c[1]-a[1]/b[1])<1e-12
            assert abs(c[2]-c[1]*np.hypot(a[2]/a[1],b[2]/(b[1]*np.sqrt(2))))<1e-12
    for row,columns in p["positive_Fig3_examples"].items():
        for key,col in zip("abc",columns):
            assert np.allclose(s3["Figure_3_"+key][int(row)-1][1:],col,rtol=0,atol=2e-14)
    s4=sheets(4)
    for key,col in zip("def",p["negative_SEM_conditional"]["fig4_d_e_f"]):
        assert np.allclose(s4["Figure_4_"+key][14][1:],col,rtol=0,atol=2e-14)
    for row in [p["negative_example"],p["negative_t2p4"]]:
        i=row["Excel row"]-1
        assert np.allclose(row["site"],s4["Figure_4_b"][i][2:],rtol=0,atol=2e-14)
        assert np.allclose(row["Gr"],s4["Figure_4_c"][i][2:],rtol=0,atol=2e-14)


def clean(z):
    if isinstance(z,np.integer):
        return int(z)
    if isinstance(z,dict):
        return {k:clean(v) for k,v in z.items()}
    if isinstance(z,list):
        return [clean(v) for v in z]
    if isinstance(z,(float,np.floating)):
        return 0. if abs(z)<1e-12 else float(format(z,".10g"))
    return z


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--check",action="store_true")
    a.add_argument("--source-dir",type=Path)
    args=a.parse_args()
    if args.source_dir:
        check_source(args.source_dir)
    data=clean(run())
    text=json.dumps(data,ensure_ascii=False,indent=2)
    # Each of the 78 computed table rows is a human-readable, seven-column line.
    before=text[:text.index('  "positive_table":')]
    after=text[text.index('  "positive_joint_row_15":'):]
    text=before+'  "positive_table": [\n'+',\n'.join("    "+json.dumps(x) for x in data["positive_table"])+'\n  ],\n'+after+'\n'
    output=HERE/"results.json"
    if args.check:
        if output.read_text(encoding="utf-8")!=text:
            raise SystemExit("3858 results differ")
        print("3858 main results verified")
    else:
        output.write_text(text,encoding="utf-8")
