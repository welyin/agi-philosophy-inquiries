"""Transfer the all-launch bounds to finite exchangeable inventories."""
import math
from fractions import Fraction


def inventory_report(initial, flipped, denominator, pi, pf, eta):
    warm = (604,302,151)
    cold = (1024,32,1)
    counts = [warm,cold,cold,warm]
    size = sum(warm)
    assert all(sum(row)==size for row in counts)
    assert denominator == [2,32,32,2]
    def mass(word):
        return math.prod(Fraction(row[n],size) for row,n in zip(counts,word))
    assert pi==mass(initial) and pf==mass(flipped) and pi>pf
    def other_active(first):
        def conditional(second):
            return math.prod(Fraction(row[y]-int(x==y),size-1)
                             for row,x,y in zip(counts,first,second))
        return conditional(initial)+conditional(flipped)

    b = other_active(initial)
    pair = pi*b + pf*other_active(flipped)
    threshold = 7
    def marginal(n):
        c = max(0.0,1-(n-1)*float(b))
        lower = float(pi)*((1+eta)*c-1)-float(pf)
        return lower/(2*math.sqrt(float(pi*pf)))

    def row(n):
        collision = float(min(1, math.comb(n,2)*pair))
        # The same independent random index draws can generate all four tapes.
        # On the event of no repeated index in any tape the two inputs coincide.
        log_distinct = sum(math.log1p(-i/size) for i in range(n))
        preparation = -math.expm1(4*log_distinct)
        return {"stations":n, "lower_R":round(marginal(n),9),
                "one_vs_separate_controllers_same_stock_bound":round(collision,10),
                "one_vs_independent_stock_and_controllers_bound":round(min(1,preparation+collision),10)}
    last = max(n for n in range(1,size+1) if marginal(n)>threshold)
    points = sorted(set([1,2,8,100,last,min(last+1,size),size]))
    return {"inventory_per_rail":size, "any_other_given_i":str(b),
            "two_specified_active":str(pair), "last_guaranteed_marginal":last,
            "rows":[row(n) for n in points]}
