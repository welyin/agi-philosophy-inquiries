"""A finite-stock LOCC herald that can discard other active outputs."""
from fractions import Fraction
from itertools import product
import math


def rates(fidelity_lower):
    cold,warm = (1024,32,1),(604,302,151)
    rows = (cold,warm,warm,cold)
    size = sum(cold)
    i,f = (1,1,1,1),(0,2,2,0)
    def mass(words):
        prob = Fraction(1)
        for rail, row in enumerate(rows):
            left = list(row)
            for t,word in enumerate(words):
                n=word[rail]
                prob *= Fraction(left[n],size-t)
                left[n]-=1
        return prob
    out = []
    for k in (1,2,3):
        given = (f,)*k
        initial = mass(given)
        def chance(tail):
            return mass(given+tail)/initial
        n = size-k
        bad_i = n*chance((i,))
        mean = n*sum(chance((x,)) for x in (i,f))
        var = mean+n*(n-1)*sum(chance(t) for t in product((i,f),repeat=2))-mean**2
        for cap in (28,32):
            offset = cap+1-k-mean
            assert offset>0
            chance_min = initial*(1-bad_i-var/(var+offset**2))
            assert chance_min>0
            out.append({"reserved":k,"max_total_active":cap,
                        "per_stock_probability_lower":float(f"{float(chance_min):.10g}"),
                        "joint_target_fidelity_lower":round(fidelity_lower(cap),10)})
    return out
