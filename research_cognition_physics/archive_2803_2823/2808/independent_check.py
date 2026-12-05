"""Construct the 216 physical two-fermion-cell codes and every hopping edge."""
from pathlib import Path
from itertools import combinations, product
import json

OUTPUT = "independent_results.json"


def hop(occ, src, dst):
    if src not in occ or dst in occ:
        return None
    sign1 = (-1)**sum(x<src for x in occ)
    rem = set(occ)-{src}
    sign2 = (-1)**sum(x<dst for x in rem)
    return tuple(sorted(rem|{dst})), sign1*sign2


def charge(occ):
    return sum(x in (0,1) for x in occ)-1


def run():
    states = list(combinations(range(4),2))
    physical = list(product(states, repeat=3))
    counts = {}
    for n in (3,4,5):
        classes = {}
        edges = 0
        for occ in physical:
            def links(parts):
                return ((charge(parts[0])+charge(parts[1]))%n,charge(parts[2])%n)
            labels = links(occ)
            product_source = (charge(occ[0])+charge(occ[1]))*charge(occ[2])
            classes.setdefault(labels,set()).add(product_source)
            for cell in range(3):
                for src,dst in ((0,2),(1,3),(2,0),(3,1)):
                    step = hop(occ[cell],src,dst)
                    if step is None:
                        continue
                    final=list(occ)
                    final[cell]=step[0]
                    assert hop(final[cell],dst,src)==(occ[cell],step[1])
                    j=int(cell==2)
                    change=1 if dst<2 else -1
                    new=list(labels)
                    new[j]=(new[j]+change)%n
                    assert tuple(new)==links(final)
                    edges+=1
        worst=max(max(s)-min(s) for s in classes.values())
        assert worst=={3:3,4:4,5:0}[n]
        counts[str(n)]={"directed_fermion_hops":edges,"max_source_diameter":worst}
    return {"physical_code_states":len(physical),"enumeration":counts,
            "arbitrary_spectator":"basis intertwining tensors with its identity"}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    target = Path(__file__).with_name(OUTPUT)
    if args.write:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    else:
        assert json.loads(target.read_text(encoding="utf8")) == result
    print("PASS", OUTPUT)
