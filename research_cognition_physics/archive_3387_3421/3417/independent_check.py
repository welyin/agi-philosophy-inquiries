"""Miranda rectangle for the continuous sea and a neutral particle-hole load test."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
OLD=runpy.run_path(str(HERE.parent/"3413"/"independent_check.py"))
I=runpy.run_path(str(HERE.parent/"3415"/"independent_check.py"))["I"]
GOLD=((math.sqrt(5)-1)/2,(math.sqrt(5)+1)/2)
SBOX=(.062,.065)
DBOX=(.624,.643)


class Grid:
    def __init__(self,n=256):
        self.n=n
        table=OLD["trig_grid"](n)
        self.t=I(np.array([v.lo for v,w in table])/OLD["SCALE"],np.array([v.hi for v,w in table])/OLD["SCALE"])
        weights=np.array([w for v,w in table])
        a,b,c=np.ix_(weights,weights,weights)
        self.weights=I((a*b*c).astype(float))

    def integral(self,item,cap):
        a=item*self.weights
        count=a.lo.size
        error=4*np.finfo(float).eps*count**2*np.max(np.maximum(abs(a.lo),abs(a.hi)))/self.n**3
        error+=6*cap/2e13  # exp(256*.12)-1 > 2e13
        return I(a.lo.sum()/self.n**3-error,a.hi.sum()/self.n**3+error)

    def response(self,s,D,fields):
        t=self.t
        one,three,four=map(I,[1.,3.,4.])
        invc=(one+s*s).reciprocal()
        a=three+-(four*t)
        b=one+-(s*a)
        c=s+a
        x=four*t*b*b*invc
        h2=four*t*c*c*invc
        n0=-(four*t*b*c*invc)
        derivative=one+-(three*s*(one+-(four*t)))
        g=four*(one+-t)*derivative*derivative*invc
        xx,yy,zz=[x.axis(i) for i in range(3)]
        gx,gy=g.axis(0),g.axis(1)
        speed=four*(one+-(three*s))*(one+-(three*s))*invc
        totals={k:I(0.) for k in fields}
        for m in OLD["masses_squared"]():
            u2=I(m.lo/OLD["SCALE"],m.hi/OLD["SCALE"])
            dial=u2*D*D*invc
            m2=dial*(one+s)*(one+s)
            mdm=dial*(one+-(s*s))
            dm2=dial*(one+-s)*(one+-s)
            w=xx+yy+zz+m2
            iw=w.reciprocal()
            ie=w.sqrt().reciprocal()
            N=n0.axis(0)+n0.axis(1)+n0.axis(2)+mdm
            if "T" in fields:
                totals["T"]+=self.integral(N*ie,120)
            if "K" in fields:
                L=h2.axis(0)+h2.axis(1)+h2.axis(2)+dm2
                totals["K"]+=self.integral(ie*(w+N*N*iw+-L),5e4)
            if "F" in fields:
                poly=gx+-speed+speed*yy*iw+-(I(5.)*gx*xx*yy*iw*iw)
                totals["F"]+=self.integral(I(.25)*gy*ie*iw*poly,4e7)
            if "FD" in fields:
                poly=I(-1.5)*(gx+-speed)+-(I(2.5)*speed*yy*iw)+I(17.5)*gx*xx*yy*iw*iw
                dw=I(2.)*m2*D.reciprocal()
                totals["FD"]+=self.integral(I(.25)*gy*dw*ie*iw*iw*poly,1e10)
        return totals


def certificate():
    grid=Grid()
    smid=sum(SBOX)/2
    bound=grid.response(I(*SBOX),I(*DBOX),{"K","FD"})
    # Divide the D sides into four cells so the signed mean is not lost to interval dependency.
    ffaces=[]
    for s in SBOX:
        pieces=[]
        nodes=np.linspace(*DBOX,5)
        for a,b in zip(nodes,nodes[1:]):
            centre=(a+b)/2
            y=grid.response(I(s),I(centre),{"F"})["F"]
            width=max(abs(bound["FD"].lo),abs(bound["FD"].hi))*(b-a)/2+1e-13
            pieces.append((y.lo-width,y.hi+width))
        ffaces.append([min(v[0] for v in pieces),max(v[1] for v in pieces)])
    tfaces=[]
    for D in DBOX:
        y=grid.response(I(smid),I(D),{"T"})["T"]
        width=max(abs(bound["K"].lo),abs(bound["K"].hi))*(SBOX[1]-SBOX[0])/2+1e-13
        tfaces.append([y.lo-width,y.hi+width])
    assert bound["K"].lo>0 and ffaces[0][1]<0<ffaces[1][0] and tfaces[0][1]<0<tfaces[1][0], (bound["K"].as_list(),ffaces,tfaces)
    return {"s":list(SBOX),"D":list(DBOX),"F_on_s_faces":ffaces,"physical_torque_on_D_faces":tfaces,
            "K_everywhere":bound["K"].as_list(),"partial_D_F_everywhere":bound["FD"].as_list()}


def neutral_test():
    angle,D=.06346488749201,.63344563392817
    k=math.pi/12
    rows=[]
    for u,u2 in zip(GOLD,OLD["masses_squared"]()):
        def cost(q):
            m=D*u*(math.cos(q)+math.sin(q))
            f=2*(math.cos(q)*math.sin(k)-math.sin(q)*math.sin(3*k))
            return 2*math.hypot(m,f)
        f=2*(math.cos(angle)*math.sin(k)-math.sin(angle)*math.sin(3*k))
        h=-2*(math.sin(angle)*math.sin(k)+math.cos(angle)*math.sin(3*k))
        m=D*u*(math.cos(angle)+math.sin(angle))
        dm=D*u*(math.cos(angle)-math.sin(angle))
        force=-2*(f*h+m*dm)/math.hypot(f,m)
        fd=-(cost(angle+1e-5)-cost(angle-1e-5))/(2e-5)
        assert abs(fd-force)<2e-8
        # For k=pi/12 use sin(k)=(sqrt(6)-sqrt(2))/4 and sin(3k)=sqrt(2)/2.
        s=I(*SBOX)
        c=(I(1.)+s*s).sqrt().reciprocal()
        u_interval=I(u2.lo/OLD["SCALE"],u2.hi/OLD["SCALE"]).sqrt()
        du=I(*DBOX)*u_interval
        k1=(I(6.).sqrt()+-I(2.).sqrt())*I(.25)
        k3=I(2.).sqrt()*I(.5)
        field=I(2.)*c*(k1+-(s*k3))
        slope=I(-2.)*c*(s*k1+k3)
        mass=du*c*(I(1.)+s)
        mass_slope=du*c*(I(1.)+-s)
        energy=(field*field+mass*mass).sqrt()
        interval=I(-2.)*(field*slope+mass*mass_slope)*energy.reciprocal()
        rows.append({"u":u,"gap":cost(angle),"excess_torque":force,"torque_energy_difference":fd,
                     "torque_on_entire_rectangle":interval.as_list()})
    assert rows[0]["torque_on_entire_rectangle"][0]>0>rows[1]["torque_on_entire_rectangle"][1]
    return {"held_angle":angle,"D":D,"k":[k,0,0],"minimum_periodic_length_x":24,
            "channels_light_heavy":rows}


def run():
    return {"certificate":certificate(),"neutral_pair_per_excitation":neutral_test()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-10),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    out=run()
    target=HERE/"independent_results.json"
    if opt.check:
        compare(out,json.loads(target.read_text(encoding="utf-8")))
        print("3417 independent --check passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
