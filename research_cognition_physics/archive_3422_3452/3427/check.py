"""Switch a physical line; propagate directional amplitudes and tagged echoes."""
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent


def edge(a,b):
    return tuple(sorted((a,b)))


class Network:
    def __init__(self,cfg,latch):
        nx,ny=cfg["period"]
        def site(x,y):
            return (x%nx)*ny+(y%ny)
        self.ports={key:site(*v) for key,v in cfg["terminals"].items()}
        edges={edge(site(x,y),site(x+dx,y+dy))
               for x in range(nx) for y in range(ny) for dx,dy in ((1,0),(0,1),(1,-1))}
        a,b,c,d=(self.ports[key] for key in "ABCD")
        if latch:
            edges.remove(edge(a,b))
            edges.add(edge(c,d))
        self.edges=sorted(edges)
        self.edge_index={e:j for j,e in enumerate(self.edges)}
        self.src=np.array([u for a,b in self.edges for u in (a,b)])
        self.dst=np.array([u for a,b in self.edges for u in (b,a)])
        self.degree=np.bincount(self.src,minlength=nx*ny)
        self.neighbors=[set(self.dst[self.src==v]) for v in range(nx*ny)]

    def shell(self,v):
        neighbors=self.neighbors[v]
        perim=sorted(edge(a,b) for a,b in itertools.combinations(neighbors,2)
                     if b in self.neighbors[a])
        # Verify that the induced graph on the neighbors is one simple cycle.
        local={a:self.neighbors[a]&neighbors for a in neighbors}
        assert all(len(adj)==2 for adj in local.values())
        start=min(neighbors)
        visited,stack=set(),[start]
        while stack:
            u=stack.pop()
            if u not in visited:
                visited.add(u)
                stack.extend(local[u]-visited)
        assert visited==neighbors
        return perim,start

    def response(self,source,receiver,steps,polarity=None,marker=None):
        amp=(self.src==source)/np.sqrt(self.degree[source])
        weights=np.ones_like(self.src) if polarity is None else np.repeat(polarity,2)
        out=[]
        for _ in range(steps):
            amp=amp*weights
            node_sum=np.bincount(self.dst,weights=amp,minlength=len(self.degree))
            out.append(node_sum[receiver]/np.sqrt(self.degree[receiver]))
            doubled=2*node_sum/self.degree
            if marker is not None:
                # At the tagged node the bright scattering eigenvalue goes +1 -> -1.
                doubled[marker]=0.
            amp=doubled[self.src]-amp[np.arange(len(amp))^1]
            assert abs(np.dot(amp,amp)-1)<2.e-13
        return np.array(out)

    def tagged_echo(self,a,b):
        direct=self.response(a,b,4)
        dist=int(np.flatnonzero(abs(direct)>1.e-12)[0])+1
        # Difference of two return amplitudes divided by the tag change -2.
        ordinary=self.response(a,a,2*dist)
        marked=self.response(a,a,2*dist,marker=b)
        extracted=(marked-ordinary)/(-2)
        assert np.max(abs(extracted[:-1]))<1.e-13
        assert abs(extracted[-1]-direct[dist-1]**2)<1.e-13
        return {"oneway_steps":dist,"first_ordinary_oneway_amplitude":float(direct[dist-1]),
                "roundtrip_steps":2*dist,"first_tagged_echo_coefficient":float(extracted[-1])}

    def tagged_cycle(self,v):
        ring,start=self.shell(v)
        d=len(ring)
        idx=[self.edge_index[e] for e in ring]
        total=np.zeros(d+2)
        for bits in itertools.product((-1.,1.),repeat=d):
            signs=np.ones(len(self.edges))
            signs[idx]=bits
            total+=np.prod(bits)*self.response(start,start,d+2,signs)
        total/=2**d
        expected=float(np.prod([2/self.degree[u] for u in self.neighbors[v]]))
        assert np.max(abs(total[:d-1]))<2.e-13 and abs(total[d-1]-expected)<1.e-13
        return {"neighbor_cycle_length":d,"interferometer_settings":2**d,
                "first_cycle_amplitude":float(total[d-1]),
                "next_two_signed_bins":total[d:].tolist(),"degree_defect_units":6-d}

    def inventory(self):
        triangles=sum(len(self.shell(v)[0]) for v in range(len(self.degree)))//3
        return {"nodes":len(self.degree),"physical_lines":len(self.edges),"triangles":triangles,
                "total_degree_defect":int(np.sum(6-self.degree))}


def latch_pulse(h,load):
    t=np.pi/(2*h)
    z=(1-load)*np.sqrt(3)*h
    matrix=np.array([[z,-h],[-h,-z]])
    w,v=np.linalg.eigh(matrix)
    out=v@(np.exp(-1j*w*t)*v[0])
    return {"source":load,"duration":t,"latched_new_diagonal_probability":float(abs(out[1])**2)}


def run(cfg):
    tau0=cfg["line_length"]*np.sqrt(cfg["inductance_per_length"]*cfg["capacitance_per_length"])
    rows=[]
    for load in (0,1):
        graph=Network(cfg,load)
        cycles={name:graph.tagged_cycle(graph.ports[name]) for name in cfg["read_nodes"]}
        pairs={a+b:graph.tagged_echo(graph.ports[a],graph.ports[b]) for a,b in cfg["holdout_pairs"]}
        clocks=[]
        for rate in cfg["independent_clock_tests"]:
            tau=tau0/rate
            clocks.append({"common_rate":rate,"reference_return_period":2*tau,
                           "echo_times":{key:v["roundtrip_steps"]*tau for key,v in pairs.items()},
                           "cycle_times":{key:v["neighbor_cycle_length"]*tau for key,v in cycles.items()}})
        rows.append({"source":load,"inventory":graph.inventory(),"degrees":
                     {k:int(graph.degree[v]) for k,v in graph.ports.items()},
                     "return_ports":pairs,"neighbor_loops":cycles,"clock_tests":clocks})
    sigma=cfg["wavepacket_sigma_over_tau"]
    tail=np.exp(-1/(2*sigma*sigma))
    return {"write_operation":[latch_pulse(cfg["set_pulse_h"],n) for n in (0,1)],
            "states":rows,"other_arrival_bins_at_peak_absolute_bound":2*tail/(1-tail)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1.e-8,abs_tol=2.e-13),(a,b)


if __name__=="__main__":
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if "--check" in sys.argv:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3427 controlled physical diagonal, echoes, clock scaling and coherent cycles verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
