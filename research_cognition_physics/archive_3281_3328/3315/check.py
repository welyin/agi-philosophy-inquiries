import argparse
import hashlib
import json
import math
from pathlib import Path
import pickletools

import numpy as np


HERE=Path(__file__).resolve().parent
SOURCE_MD5="3c1779714335b435b3342dcf8dd336dc"


def extract_source(path):
    # Parse literal bytes only. No pickle opcode or imported global is executed.
    data=path.read_bytes()
    if hashlib.md5(data).hexdigest()!=SOURCE_MD5:
        raise ValueError("unexpected Zenodo file checksum")
    ops=list(pickletools.genops(data))
    labels=[value for op,value,_ in ops if op.name=="SHORT_BINUNICODE"]
    assert labels[-27:]==[f"A_t[{i}]" for i in range(14)]+[f"D_t[{i}]" for i in range(1,14)]
    blocks=[value for op,value,_ in ops if op.name in ("SHORT_BINBYTES","BINBYTES") and len(value)>100]
    assert [len(b) for b in blocks]==[14*8,27*8,27*27*8]
    q,mean,entries=[np.frombuffer(b,dtype="<f8") for b in blocks]
    cov=entries.reshape(27,27)
    assert q[0]==0 and np.all(np.diff(q)>0)
    np.testing.assert_allclose(cov,cov.T,atol=1e-12)
    # D(0) is absent. All derived observables use precisely the other 26 entries.
    return {"source_doi":"10.5281/zenodo.17103070","source_md5":SOURCE_MD5,
            "table_order":"Nonzero bins, all 13 A then 13 D. Covariance stores lower triangles by row.",
            "q_squared_GeV2":q[1:].tolist(),"mean":mean[1:].tolist(),
            "covariance_lower_rows":[cov[i,1:i+1].tolist() for i in range(1,27)],
            "mass_am":0.7461,"mass_am_sigma":0.0045,"scale_fm":0.098,"hbar_c_GeV_fm":0.1973269804,
            "mass_source":"https://arxiv.org/abs/2402.03096, Table 1, independent beta=5.95 Wilson ensemble",
            "alternative_am":0.750,"low_bin_count":6}


def compute(c):
    q=np.array(c["q_squared_GeV2"])
    mean=np.array(c["mean"])
    count=len(q)
    cov=np.zeros((2*count,2*count))
    for i,row in enumerate(c["covariance_lower_rows"]):
        cov[i,:i+1]=row
        cov[:i+1,i]=row
    np.linalg.cholesky(cov)
    mass_scale=c["hbar_c_GeV_fm"]/c["scale_fm"]
    mass=c["mass_am"]*mass_scale
    mass_error=c["mass_am_sigma"]*mass_scale
    split=c["low_bin_count"]
    def std(vector):
        return float(np.sqrt(vector@cov@vector))

    def band(index,mu):
        weights=np.zeros(count)
        weights[index]=1
        weights/=sum(weights)
        k=q/(4*mu**2+q)
        cw=np.r_[weights,np.zeros(count)]
        dw=np.r_[np.zeros(count),-weights*k]
        a,d=cw@mean,dw@mean
        ratio=d/a
        grad=(dw-ratio*cw)/a
        # Ratio of correlated normals, conditional on the explicit reference mass.
        z=1.959963984540054
        quad=a*a-z*z*(cw@cov@cw)
        lin=-2*a*d+2*z*z*(cw@cov@dw)
        const=d*d-z*z*(dw@cov@dw)
        assert quad>0 and lin**2>4*quad*const
        root=np.sort(np.roots([quad,lin,const])).real
        return {"slow_over_null":float(1+ratio),"correlated_stat_se":std(grad),
                "fieller_95_at_fixed_mass":(1+root).tolist(),
                "slow_minus_null_div_E":float(d),"linear_difference_stat_se":std(dw)},grad

    def with_mass(index):
        at,grad=band(index,mass)
        at["mass_shift_one_sigma"]=abs(band(index,mass+mass_error)[0]["slow_over_null"]-
                                       band(index,mass-mass_error)[0]["slow_over_null"])/2
        at["using_alternative_mass"]=band(index,mass_scale*c["alternative_am"])[0]["slow_over_null"]
        return at,grad

    observations=[]
    for i,x in enumerate(q):
        E=math.sqrt(mass**2+x/4)
        ki=x/(4*E*E)
        A,D=mean[i],mean[count+i]
        row,_=with_mass([i])
        H00=E*(A+ki*D)
        Tperp=-E*ki*D
        row.update({"Q2":x,"A":A,"D":D,"A_se":math.sqrt(cov[i,i]),"D_se":math.sqrt(cov[count+i,count+i]),
                    "rho_AD":cov[i,count+i]/math.sqrt(cov[i,i]*cov[count+i,count+i]),
                    "energy_Breit_GeV":H00,"transverse_stress_GeV":Tperp,"null_amplitude_div_E":A,
                    "longitudinal_stress_GeV":0.})
        assert abs((H00+2*Tperp)/(H00+Tperp)-row["slow_over_null"])<1e-12
        observations.append(row)
    low,gl=with_mass(slice(None,split))
    high,gh=with_mass(slice(split,None))
    double=high["slow_over_null"]/low["slow_over_null"]
    double_grad=(gh-double*gl)/low["slow_over_null"]
    def double_at_mass(mu):
        return band(slice(split,None),mu)[0]["slow_over_null"]/band(slice(None,split),mu)[0]["slow_over_null"]
    chi2=float(mean[count:]@np.linalg.solve(cov[count:,count:],mean[count:]))
    x=chi2/2
    survival=math.erfc(math.sqrt(x))
    for j in range(count//2):
        a=j+0.5
        survival+=math.exp(a*math.log(x)-x-math.lgamma(a+1))
    return {"mass_GeV":mass,"mass_stat_se_GeV":mass_error,"bins":observations,"low":low,"high":high,
            "high_low_relative_gain_calibrated":double,"high_low_joint_cov_se":std(double_grad),
            "high_low_mass_shift_one_sigma":abs(double_at_mass(mass+mass_error)-double_at_mass(mass-mass_error))/2,
            "low_high_correlation":float(gl@cov@gh/(std(gl)*std(gh))),
            "D_zero_chi2_13_components":chi2,"D_zero_gaussian_reference_p":survival}


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            close(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=3e-11),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    group.add_argument("--check",action="store_true")
    group.add_argument("--extract-source",type=Path)
    group.add_argument("--verify-source",type=Path)
    args=p.parse_args()
    inputs=HERE/"inputs.json"
    if args.extract_source:
        inputs.write_text(json.dumps(extract_source(args.extract_source),indent=2)+"\n",encoding="utf8")
    elif args.verify_source:
        close(extract_source(args.verify_source),json.loads(inputs.read_bytes()))
        print("3315 Zenodo literal numerical arrays and labels verified")
    else:
        result=compute(json.loads(inputs.read_bytes()))
        out=HERE/"results.json"
        if args.check:
            close(result,json.loads(out.read_bytes()))
            print("3315 correlated glueball projections OK")
        else:
            out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
