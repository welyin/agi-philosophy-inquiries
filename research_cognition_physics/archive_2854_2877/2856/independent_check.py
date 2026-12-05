"""Ray echoes with a receding massive clock, integrated in central proper time."""
from fractions import Fraction
from pathlib import Path
import argparse
import json
import math

HERE=Path(__file__).resolve().parent

def friedmann(a,mix):
    cold,moving,light=mix
    return (cold+moving*math.hypot(1,.75/a)/1.25)/a+light/a**2

def acceleration(a,k,mix):
    cold,moving,light=mix
    e=math.hypot(1,.75/a)
    return -k/2*(cold/a**2+moving/1.25*(e/a**2+.75**2/(a**4*e))+2*light/a**3)

def law(y,k,p,mix):
    a,h,eta,x,tau=y
    energy=math.hypot(a,p)
    return (h,acceleration(a,k,mix),1/a,p/(a*energy),a/energy)

def step(y,dt,k,p,mix):
    k1=law(y,k,p,mix)
    k2=law(tuple(x+dt*v/2 for x,v in zip(y,k1)),k,p,mix)
    k3=law(tuple(x+dt*v/2 for x,v in zip(y,k2)),k,p,mix)
    k4=law(tuple(x+dt*v for x,v in zip(y,k3)),k,p,mix)
    return tuple(z+dt*(a+2*b+2*c+d)/6 for z,a,b,c,d in zip(y,k1,k2,k3,k4))

def forward_to(t,y,dt,k,p,mix,condition):
    for _ in range(math.ceil(10/dt)):
        after=step(y,dt,k,p,mix)
        if condition(after)>=0:
            lo,hi=0,dt
            for _ in range(44):
                mid=(lo+hi)/2
                if condition(step(y,mid,k,p,mix))>=0:
                    hi=mid
                else:
                    lo=mid
            return t+hi,step(y,hi,k,p,mix)
        t,y=t+dt,after
    raise ArithmeticError("The registered echo should have returned.")

def times(k,dt,v,mix):
    momentum=v/math.sqrt(1-v*v)
    y=(1,0,0,1,0)
    t1,y1=forward_to(0,y,dt,k,momentum,mix,lambda b:b[2]-b[3])
    t2,y2=forward_to(t1,y1,dt,k,momentum,mix,lambda b:b[4]-y1[4]-.5)
    t3,y3=forward_to(t2,y2,dt,k,momentum,mix,lambda b:b[2]-y2[2]-y2[3])
    assert abs(y3[1]**2-k*(friedmann(y3[0],mix)-1))<3e-13
    return [t1,t2,t3]

def old_routes(k,mix):
    task=json.loads((HERE.parent/"../archive_2777_2786/2780/inputs.json").read_text(encoding="utf8"))
    docks=json.loads((HERE.parent/"../archive_2777_2786/2777/inputs.json").read_text(encoding="utf8"))["relation_docks"]
    old=json.loads((HERE.parent/"../archive_2777_2786/2780/results.json").read_text(encoding="utf8"))["branches"]
    release=task["release_time"]
    result=[]
    for i,raw in enumerate(docks):
        xyz=[x/task["c0"] for x in raw]
        vel=task["receiver_velocities_in_units_of_c0"][i]
        v=math.hypot(*vel);r=math.hypot(*xyz);q=v/math.sqrt(1-v*v)
        cosine=sum(x*w for x,w in zip(xyz,vel))/(r*v)
        def distance(arc):
            if k==0:
                return math.sqrt(r*r+arc*arc+2*r*arc*cosine)
            root=math.sqrt(k)
            hav=math.sin(root*(r-arc)/2)**2+(1+cosine)*math.sin(root*r)*math.sin(root*arc)/2
            return 2*math.asin(math.sqrt(hav))/root
        # Use t as evolution parameter; the parcel is aimed at the retarded target point.
        def evolve(y,dt,p):
            def rhs(y):
                a,h,eta,arc,tau,parcel=y
                e=math.hypot(a,q)
                return (h,acceleration(a,k,mix),1/a,q/(a*e),a/e,p/(a*math.hypot(a,p)))
            def advance(y,f,d):
                return tuple(x+d*z for x,z in zip(y,f))
            f=rhs(y);g=rhs(advance(y,f,dt/2));h=rhs(advance(y,g,dt/2));j=rhs(advance(y,h,dt))
            return tuple(x+dt*(i+2*u+2*v+w)/6 for x,i,u,v,w in zip(y,f,g,h,j))
        def until(t,y,p,fn):
            dt=.005
            for _ in range(1500):
                more=evolve(y,dt,p)
                if fn(more)>=0:
                    l,b=0,dt
                    for _ in range(44):
                        mid=(l+b)/2
                        if fn(evolve(y,mid,p))>=0: b=mid
                        else: l=mid
                    return t+b,evolve(y,b,p)
                t,y=t+dt,more
            raise ArithmeticError("intersection missing")
        y=(1,0,0,0,0,0)
        for _ in range(40):
            y=evolve(y,release/40,0)
        v0=task["massive_speed_fraction"]
        parcel_p=y[0]*v0/math.sqrt(1-v0*v0)
        hit,state=until(release,y,parcel_p,lambda z:z[5]-distance(z[3]))
        target_tau=state[4]+task["rest_processing_times"][i]
        commit,committed=until(hit,state,parcel_p,lambda z:z[4]-target_tau)
        goal_eta=committed[2]+distance(committed[3])
        ack,last=until(commit,committed,parcel_p,lambda z:z[2]-goal_eta)
        assert target_tau<task["receiver_clock_deadlines"][i]
        if k==0:
            assert max(abs(x-old[i][name]) for x,name in [(hit,"meeting_lab_time"),(target_tau,"receiver_clock_at_commit"),(ack,"source_clock_at_ack")])<1e-9
        result.append({"meeting":hit,"commit_proper_time":target_tau,"ack_source_time":ack,"deadline_margin":task["receiver_clock_deadlines"][i]-target_tau})
    return result

def calculate():
    old=json.loads((HERE.parent/"../archive_2777_2786/2779/inputs.json").read_text(encoding="utf8"))
    speed=old["observer_velocities"][0][0]/old["c0"]
    assert abs(speed-.6)<1e-14
    # Differentiate the exact timelike and radial null event equations at k=0.
    b=Fraction(3,5);first=1/(1-b);second=first+Fraction(5,8);third=1+(1+b)*second
    h=b*(1-b*b)/12
    d1=h*first**3/(1-b)
    d2=d1+(1+b*b)*(second**3-first**3)/12
    slope=(1+b)*d2+h*second**3-third**3/12
    assert slope==-Fraction(1183,96)
    cases={}
    for k in (0,.00025,.001):
        coarse=times(k,.01,speed,(1,0,0))
        fine=times(k,.005,speed,(1,0,0))
        assert max(abs(u-v) for u,v in zip(coarse,fine))<1e-11
        cases[str(k)]={"central_event_times_over_L":fine,
                       "passes_holdout_deadline":fine[-1]<5.994,
                       "offset_from_flat":fine[-1]-6}
    assert cases["0.001"]["passes_holdout_deadline"] and not cases["0.00025"]["passes_holdout_deadline"]
    mix=(.90,.09,.01)
    mixed={str(k):times(k,.005,speed,mix) for k in (.00025,.001)}
    noncollinear={str(k):old_routes(k,mix) for k in (0,.00025,.001)}
    return {"positive_inventory_radial_times":mixed,"original_2780_routes":noncollinear,"beta":speed,"derivative_wrt_KL_squared_at_zero":str(slope),"cases":cases}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    mode=parser.parse_args()
    data=calculate()
    out=HERE/"independent_results.json"
    if mode.check:
        old=json.loads(out.read_text(encoding="utf8"))
        assert old["derivative_wrt_KL_squared_at_zero"]==data["derivative_wrt_KL_squared_at_zero"]
        for key,rows in data["original_2780_routes"].items():
            for i,row in enumerate(rows):
                assert all(math.isclose(value,old["original_2780_routes"][key][i][name],abs_tol=2e-11) for name,value in row.items())
        for key,vals in data["positive_inventory_radial_times"].items():
            assert all(abs(x-y)<2e-11 for x,y in zip(vals,old["positive_inventory_radial_times"][key]))
        for key,row in data["cases"].items():
            for x,y in zip(row["central_event_times_over_L"],old["cases"][key]["central_event_times_over_L"]):
                assert math.isclose(x,y,abs_tol=2e-11,rel_tol=0)
            assert row["passes_holdout_deadline"]==old["cases"][key]["passes_holdout_deadline"]
    else:
        out.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n",encoding="utf8")
    print(data["cases"]["0.001"]["central_event_times_over_L"])
