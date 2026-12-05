"""Spin-trace and angular quadrature for inverse muon production in a two-beam COM."""
from pathlib import Path
import json

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
ZERO = np.zeros((2,2))
SIGMA = [np.array(a) for a in ([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]])]
GA = np.array([np.block([[I2,ZERO],[ZERO,-I2]])]+[np.block([[ZERO,s],[-s,ZERO]]) for s in SIGMA])
PL = (np.eye(4)-1j*GA[0]@GA[1]@GA[2]@GA[3])/2
G = GA@PL
METRIC = np.diag([1.,-1.,-1.,-1.])


def slash(p):
    return np.einsum("i,ijk->jk",METRIC@p,GA)


def tensor(a,b):
    return np.einsum("mab,nba->mn",a@G,b@G)


def dsigma(z, mw, g, cm=400., me=.00051099895, mm=.1056583755):
    s = cm**2
    pin, pout = (s-me**2)/(2*cm), (s-mm**2)/(2*cm)
    e3=cm-pout
    co=(2*pin*e3-mm**2-z)/(2*pin*pout)
    assert abs(co)<1
    p1=np.array([pin,0,0,pin])
    p3=np.array([e3,pout*np.sqrt(1-co**2),0,pout*co])
    tot=np.array([cm,0,0,0])
    p2,p4=tot-p1,tot-p3
    A=tensor(slash(p3)+mm*np.eye(4),slash(p1))
    B=tensor(slash(p4),slash(p2)+me*np.eye(4))
    q=METRIC@(p1-p3)
    assert abs(q@METRIC@q+z)<1e-8
    outputs=[]
    for coupler in (METRIC,METRIC-np.outer(q,q)/mw**2):
        spin=np.einsum("mn,rs,mr,ns->",A,B,coupler,coupler).real
        # One incident neutrino helicity; average incident electron spin.
        outputs.append(g**4*spin/(8*(z+mw**2)**2*16*np.pi*(s-me**2)**2))
    return np.array(outputs)


def integration(mw,g,windows):
    x,w=leggauss(12)
    fitted=[]
    for lo,hi in windows:
        table=np.array([dsigma((lo+hi)/2+(hi-lo)*v/2,mw,g) for v in x])
        fitted.append((hi-lo)*(w@table)/2)
    return np.array(fitted)


if __name__=="__main__":
    windows=[(640,1280),(6400,9600),(2600,3900)]
    me,mm,cm=.00051099895,.1056583755,400.
    m0,g0,m1=80.3692,.65,120.
    x=integration(m0,g0,windows)
    base=integration(m1,1.,windows)
    g1=(x[0,0]/base[0,0])**.25
    y=integration(m1,g1,windows)
    pole=lambda lo,hi,m,g: g**4/(32*np.pi)*(cm**2-mm**2)/(cm**2-me**2)*(hi-lo)/((m*m+lo)*(m*m+hi))
    for m,g,table in ((m0,g0,x),(m1,g1,y)):
        ref=[pole(lo,hi,m,g) for lo,hi in windows]
        assert max(abs(table[:,0]/ref-1))<1e-12
        assert max(abs(table[:,1]/table[:,0]-1))<2e-8
    stress=dsigma(500.,20.,.6,80.,3.,12.)
    assert abs(stress[1]/stress[0]-1)>1e-7
    lumi=2.4e7
    N=2**40
    def till_first(sigma):
        return -np.expm1(N*np.log1p(-lumi*sigma/N))
    def bounded_tickets(rates):
        scenes = []
        for ca in (.96,1.04):
            for cb in (.96,1.04):
                for cc in (.96,1.04):
                    r = rates*np.array([ca,cb,cc])
                    a = till_first(sum(r[:2]))
                    c = a*r[0]/sum(r[:2])
                    third = till_first(r[2])
                    for da in (-.002,.002):
                        for dc in (-.002,.002):
                            scenes.append([(c+dc)/(a+da),a+da,c+dc,third-.002,third+.002])
        table=np.array(scenes)
        return {"C_over_A": [table[:,0].min(),table[:,0].max()],
                "A":[table[:,1].min(),table[:,1].max()],
                "C":[table[:,2].min(),table[:,2].max()],
                "third_win":[table[:,3].min(),table[:,4].max()]}
    cases=[bounded_tickets(tbl[:,1]) for tbl in (x,y)]
    assert cases[0]["C_over_A"][0] > cases[1]["C_over_A"][1]
    assert cases[0]["third_win"][1] < cases[1]["third_win"][0]
    out={
        "transverse_and_full_spin_trace_bin_cross_sections":x.tolist(),
        "competing_bin_cross_sections":y.tolist(),"first_bin_matched_g":g1,
        "win3_to_win1_ratios":[float(x[2,0]/x[0,0]),float(y[2,0]/y[0,0])],
        "rate_and_raw_ticket_error_enclosures_at_vertices":cases,
        "finite_first_hit_separate_window_probabilities": [till_first(x[:,1]).tolist(),till_first(y[:,1]).tolist()],
        "electron_rest_target_required_neutrino_energy_GeV":(cm**2-me**2)/(2*me),
        "electron_rest_target_with_400GeV_neutrino_s_GeV2":2*me*400+me**2,
        "artificial_heavy_spin_trace_longitudinal_rate_shift":float(stress[1]/stress[0]-1)
    }
    (HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))
