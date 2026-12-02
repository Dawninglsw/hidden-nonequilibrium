"""Outward rational enclosures for the two-clock comparison. Python 3 standard library."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb

SCALE = 10**42


def ceil_div(a, b):
    return -((-a)//b)


class I:
    """Endpoints are integers in units of 1/SCALE."""
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def __add__(self, other):
        return I(self.lo+other.lo, self.hi+other.hi)

    def __sub__(self, other):
        return I(self.lo-other.hi, self.hi-other.lo)

    def __mul__(self, other):
        products = [a*b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return I(min(products)//SCALE, ceil_div(max(products), SCALE))

    def __truediv__(self, other):
        assert other.lo > 0
        ratios = [(a*SCALE,b) for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return I(min(a//b for a,b in ratios), max(ceil_div(a,b) for a,b in ratios))

    def scale(self, a, b=1):
        assert b > 0 and a >= 0
        return I(self.lo*a//b, ceil_div(self.hi*a,b))

    def power(self,n):
        assert n >= 0 and self.lo >= 0
        if n == 0:
            return ONE
        y = self.power(n//2)
        y = y*y
        return y*self if n%2 else y


def rat(x):
    f = F(x)
    return I(SCALE*f.numerator//f.denominator, ceil_div(SCALE*f.numerator,f.denominator))


ZERO, ONE, U, ALPHA = map(rat,(0,1,'1/5','1/20'))
GAP = rat('0.0012')


@lru_cache(None)
def e_minus(x):
    # Taylor series at a nonnegative rational x. After term 140 the
    # magnitudes decrease. The two consecutive partial sums bracket exp(-x).
    assert F(0) <= x <= 18
    term = total = F(1)
    for n in range(1,141):
        term *= -x/n
        total += term
    lo = rat(total-term*x/141)
    hi = rat(total)
    return I(lo.lo, hi.hi)


def label(i):
    return i%15//3 if i<30 else ((i-30)//2+i%2)%5


def integer_rows(backward):
    """Entries of 60000*(I+Q0/6), a nonnegative integer matrix."""
    for i in range(40):
        if i<30:
            off = 15*(i//15)
            plus, minus = off+(i+1)%15, off+(i-1)%15
            fast, slow = (plus,minus) if (i<15) != backward else (minus,plus)
            yield [(39899,i),(20000,fast),(100,slow),(1,(i+15)%30)]
        else:
            yield [(10000,i),(50000,30+((i-30)^1))]


@lru_cache(None)
def endpoints(t, backward):
    # R^k indicators carried as exact integers / (60000^k). The Taylor
    # weights of exp(6t R) are also exact rationals before final rounding.
    rows = list(integer_rows(backward))
    numer = [[int(label(i)==j) for j in range(5)] for i in range(40)]
    selected = [i for i in range(40) if label(i)==0]
    values = [[F(v) for v in numer[i]] for i in selected]
    factor = F(1)
    for k in range(1,121):
        numer = [[sum(w*numer[j][c] for w,j in row) for c in range(5)] for row in rows]
        factor *= 6*t/(60000*k)
        for ii,i in enumerate(selected):
            for j in range(5):
                values[ii][j] += factor*numer[i][j]
    ex = e_minus(6*t)
    from math import factorial
    tail = ex * rat((6*t)**121 / factorial(121) / (1-6*t/122))
    assert tail.hi < 10**8  # 10^-34 in probability units
    return [[rat(v)*ex + I(0,tail.hi) for v in row] for row in values]


@lru_cache(None)
def sides(t,r):
    s = e_minus(t*r)
    return tuple([[U+s*(v-U) for v in row] for row in endpoints(t,back)]
                 for back in (True,False))


def weighted(vals,h):
    # The eight middle states have 6 ring and 2 dimer entries.
    return rat(h)*sum(vals[:6],ZERO).scale(1,6) + rat(1-h)*sum(vals[6:],ZERO).scale(1,2)


@lru_cache(None)
def tables(t,r):
    l,rgt=sides(t,r)
    pairs=[[l[k][i]*rgt[k][j] for k in range(8)] for i in range(5) for j in range(5)]
    return [[weighted(pair,h) for pair in pairs] for h in (0,1)]


def moment(r,h,fit):
    b,c=tables(F(3),r)
    k=rat(fit*20)
    v0=rat('.860708') + rat('.038592')*k
    scale=e_minus(3*(r-F('.05')))
    v,ua,ub=scale*v0,scale*rat('.00194')*k,scale*rat('.00001')
    w=ONE-rat('2.272')*rat(h)
    delta=rat('.00216')*k
    m=[(ONE-delta).scale(1,2),ZERO,delta,ZERO,(ONE-delta).scale(1,2)]
    assert 0 < w.lo <= w.hi < SCALE and min(ua.lo,ub.lo)>0 and max(ua.hi,ub.hi)<v.lo and v.hi<SCALE
    comps=[(w*m[-j],ua,[m[(i-j)%5] for i in range(5)]) for j in range(5)]
    comps.append((ONE-w,ub,[U]*5))
    H=[ZERO]*25
    for weight,u,local in comps:
        g=[(u if i==0 else ZERO)+(v-u)*x+(ONE-v)*U for i,x in enumerate(local)]
        for i in range(5):
            for j in range(5):
                H[5*i+j]=H[5*i+j]+weight*g[i]*g[j]
    total=ZERO
    for b0,b1,q in zip(b,c,H):
        p=rat(1-h)*b0+rat(h)*b1
        total=total+p*(p/q).power(5)
    return total


def active_mixed(h,l,r):
    return weighted([(x[2]+x[3])*(y[2]+y[3]) for x,y in zip(l,r)],h)


def signed(h,l,r):
    return weighted([(x[2]-x[3])*(y[2]-y[3]) for x,y in zip(l,r)],h)


@lru_cache(None)
def edge_stats(h,r0,r1):
    left0,right0=sides(F('2.25'),r0)
    left1,right1=sides(F('2.25'),r1)
    act=[active_mixed(h,left0,right0),active_mixed(h,left1,right1),
         (active_mixed(h,left0,right1)+active_mixed(h,left1,right0)).scale(1,2)]
    # Quadratic Bernstein coefficients for the activity; the signed
    # expectation is proportional to the square of reset survival.
    D=[signed(h,left0,right0),signed(h,left1,right1)]
    return min(x.lo for x in act),max(x.hi for x in act),max(x.hi for x in D)


@lru_cache(None)
def cutoff(m):
    mass=F(2**m,20)
    for k in range(m+1):
        if mass<=comb(m,k):
            return k,rat(mass/comb(m,k))
        mass-=comb(m,k)
    raise ArithmeticError("no binomial boundary")


def active_power(a,q):
    prob_m=(ONE-a).power(333)
    total=ZERO
    # Keep forty-one nonnegative summands. Given m, evaluate sign mass
    # by the ordinary binomial recurrence, avoiding cancellation.
    for m in range(41):
        k,gamma=cutoff(m)
        term=(ONE-q).power(m)
        lower=ZERO
        for j in range(k):
            lower=lower+term
            term=(term*q/(ONE-q)).scale(m-j,j+1)
        total=total+prob_m*(lower+gamma*term)
        prob_m=(prob_m*a/(ONE-a)).scale(333-m,m+1)
    return total


def cell(h0,h1,r0,r1):
    edges=[edge_stats(h,r0,r1) for h in (h0,h1)]
    amin=min(v[0] for v in edges)
    amax=max(v[1] for v in edges)
    dmax=max(v[2] for v in edges)
    assert dmax < 0
    ratio=I(dmax,dmax)/I(amax,amax)
    qhigh=(ONE+ratio).scale(1,2).hi
    lower=active_power(I(amin,amin),I(qhigh,qhigh)).lo
    beta=I(lower,lower)-GAP
    assert beta.lo>ALPHA.hi
    binary=beta*(beta/ALPHA).power(5)+(ONE-beta)*((ONE-beta)/(ONE-ALPHA)).power(5)
    upper=max(moment(r0,h,(h0+h1)/2).power(333).hi for h in (h0,h1))
    return binary.lo-upper



def certify_table_point(h, r, power_pct, long_pct):
    """Certify rounding-to-nearest short power and upward-rounded long bound in Table 1."""
    h, r = F(h), F(r)
    t = F('2.25')
    l, right = sides(t, r)
    activity = active_mixed(h, l, right)
    drift = signed(h, l, right)
    q = (ONE + drift/activity).scale(1,2)
    assert 0 < q.lo <= q.hi < SCALE//2
    amin, amax = I(activity.lo,activity.lo), I(activity.hi,activity.hi)
    qlo, qhi = I(q.lo,q.lo), I(q.hi,q.hi)
    short_lo = active_power(amin,qhi).lo
    # Truncating at 40 omits at most the binomial upper tail for amax.
    term = (ONE-amax).power(333)
    keep = term
    for m in range(40):
        term = (term*amax/(ONE-amax)).scale(333-m,m+1)
        keep = keep+term
    short_hi = active_power(amax,qlo).hi + SCALE - keep.lo
    target = F(power_pct)/100
    half_digit = F(1,200000)  # one half of 0.001 percentage point
    assert rat(target-half_digit).hi < short_lo <= short_hi < rat(target+half_digit).lo
    beta = rat(F(long_pct)/100)
    binary = beta*(beta/ALPHA).power(5)+(ONE-beta)*((ONE-beta)/(ONE-ALPHA)).power(5)
    assert binary.lo > moment(r,h,h).power(333).hi
    print(f"h={h}, r={r}: short rounds to {power_pct}%, long strictly below {long_pct}%")


def certify_completion():
    """Exact ratio of positive truncated Poisson weights and a geometric remainder."""
    mean = F('393.06')
    w = total = lower_tail = F(1)
    for n in range(1,801):
        w *= mean/n
        total += w
        if n<=331:
            lower_tail += w
    remainder = (w*mean/801)/(1-mean/802)
    c_lo = 1-lower_tail/total
    c_hi = 1-lower_tail/(total+remainder)
    assert F('.999271855') < c_lo <= c_hi < F('.999271865')
    assert F('.0012')-F('.95')*(1-c_lo) > F('.000508')
    print("Marked restart completion rounds to 0.99927186; gap > 0.000508.")


if __name__=='__main__':
    for h,r,short,long in [(".040",".050","10.376","9.886"),(".050",".050","11.831","10.967"),
                           (".060",".080","11.340","9.967")]:
        certify_table_point(h,r,short,long)
    certify_completion()
    checks=[]
    for i in range(20):
        h=F(40+i,1000)
        for j in range(25):
            r=F(50+2*j,1000)
            checks.append(cell(h,h+F(1,1000),r,r+F(2,1000)))
    assert min(checks)>0
    print("500 closed parameter cells passed; short-minus-long power > 0.0012.")
    print("Smallest lower bound on binary-moment slack:", F(min(checks),SCALE))
