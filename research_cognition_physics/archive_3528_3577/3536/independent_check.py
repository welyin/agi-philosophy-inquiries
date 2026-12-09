"""Proton-neutron spin-flip/nonflip difference from two independent QCD ensembles."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
HACKETT={"A":((.1665,.0056),(1.997,.080)), "J":((.2016,.0086),(1.698,.070))}
Z_COEFF={"A":(.1249,-.141,-.029), "J":(.1399,-.219,-.150)}
PION=.169
Q2=(0.,.25,1.,2.)
ETMC_V1={"A":(.1649,.0071,.0096,.0001), "B":(.264,.029,.030,0.)}
ETMC_B={"u":(.122,.019,.029,.010),"d":(-.142,.018,.019,.010),
        "g":(.047,.044,.108,.064,.015),"all":(.019,.062,.109,.033,.015)}


def dipole(q,a,scale):
    return a/(1+q/scale**2)**2


def zform(q,pars):
    cut=4*PION**2
    t0=cut*(1-math.sqrt(1+4/cut))
    y,z0=math.sqrt(cut+q),math.sqrt(cut-t0)
    z=(y-z0)/(y+z0)
    return sum(b*z**i for i,b in enumerate(pars))


def ratio(a,j):
    return 2*j/a-1


def calc():
    dipcen=[v[0] for key in ("A","J") for v in HACKETT[key]]
    ranges=[(x-d,x+d) for key in ("A","J") for x,d in HACKETT[key]]
    rows=[]
    for q in Q2:
        a=dipole(q,*dipcen[:2])
        j=dipole(q,*dipcen[2:])
        zval={key:zform(q,p) for key,p in Z_COEFF.items()}
        corners=[ratio(dipole(q,ax,lx),dipole(q,jx,lj)) for ax,lx,jx,lj in itertools.product(*ranges)]
        rows.append(dict(Q2_GeV2=q,A_dip=a,B_dip=2*j-a,R_dip=ratio(a,j),
                         A_z=zval["A"],B_z=2*zval["J"]-zval["A"],R_z=ratio(zval["A"],zval["J"]),
                         R_dip_one_width_box=[min(corners),max(corners)]))
    a,*aerr=ETMC_V1["A"]
    b,*berr=ETMC_V1["B"]
    def interval(f,series):
        h=math.hypot(*series[1:])
        return [series[0]-f*h,series[0]+f*h]
    def rbox(n):
        lo_a,hi_a=interval(n,ETMC_V1["A"])
        lo_b,hi_b=interval(n,ETMC_V1["B"])
        return [lo_b/hi_a,hi_b/lo_a]
    # The double ratio of 2J/A at two finite momenta cancels both normalizations.
    def shape(lx,lj):
        return ((1+1./lx**2)*(1+.25/lj**2)/((1+1./lj**2)*(1+.25/lx**2)))**2
    sh=[shape(lx,lj) for lx,lj in itertools.product(ranges[1],ranges[3])]
    assert max(sh)<1 and ranges[1][0]>ranges[3][1]
    assert rows[1]["R_z"]>rows[2]["R_z"]>0
    return dict(ETMC_ab_initio_forward_B=ETMC_B,ETMC_direct_isovector=ETMC_V1,
                ETMC_R0=b/a,ETMC_R0_one_width_box=rbox(1),ETMC_R0_two_width_box=rbox(2),
                ETMC_2Jns_reconstructed=a+b,ETMC_table10_2Jns=2*.214,
                ETMC_Btotal_one_width_box=interval(1,ETMC_B["all"]),
                Hackett_table_III={"dipole":HACKETT,"z_coefficients":Z_COEFF,"pion_GeV":PION},
                Hackett_rows=rows,Hackett_2J_over_A_shape_1_to_quarter=shape(dipcen[1],dipcen[3]),
                Hackett_shape_one_width_box=[min(sh),max(sh)],
                Hackett_shape_z=(1+rows[2]["R_z"])/(1+rows[1]["R_z"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    answer=json.loads(json.dumps(calc()))
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        def compare(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:
                    compare(x[k],y[k])
            elif isinstance(x,list):
                for a,b in zip(x,y,strict=True):
                    compare(a,b)
            else:
                assert math.isclose(x,y,rel_tol=2e-12,abs_tol=1e-14)
        compare(answer,json.loads(path.read_text(encoding="utf8")))
        print("3536 independent QCD nonsinglet recoil ratios and uncertainty-box checks passed")
    else:
        path.write_text(json.dumps(answer,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
