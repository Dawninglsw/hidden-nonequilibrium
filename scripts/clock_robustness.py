"""Three-frame experiments on 333 independent stationary samples. Python 3, stdlib."""
from decimal import Decimal as D, getcontext
from functools import lru_cache
from math import comb

getcontext().prec = 60
N, ALPHA, TOL = 333, D(".05"), D("1e-32")
LABEL = [i % 15 // 3 if i < 30 else ((i-30)//2 + i%2)%5 for i in range(40)]
U = D(".2")


@lru_cache(None)
def endpoints(t, backward):
    """No-reset propagator on the five label indicators, Poisson uniformization."""
    paths = [[D(int(i == j)) for j in range(5)] for i in LABEL]
    weight = (-6*t).exp()
    out = [[weight * x for x in row] for row in paths]
    for k in range(1, 121):
        update = []
        for i, row in enumerate(paths):
            if i < 30:
                offset = i // 15 * 15
                right = offset + (i+1)%15
                left = offset + (i-1)%15
                fast, slow = (right, left) if ((i < 15) != backward) else (left, right)
                neighbors = [(i, D("3.9899")), (fast, D(2)), (slow, D(".01")),
                             ((i+15)%30, D(".0001"))]
            else:
                neighbors = [(i, D(1)), (30+((i-30)^1), D(5))]
            update.append([sum(w * paths[j][z] for j,w in neighbors)/6 for z in range(5)])
        paths = update
        weight *= 6*t/k
        for row, term in zip(out, paths):
            for j in range(5):
                row[j] += weight * term[j]
    assert weight*(6*t/121)/(1-6*t/122) < TOL/100
    return out


@lru_cache(None)
def component_tables(t, r):
    survival = (-r*t).exp()
    def side(rev):
        return [[U + survival*(x-U) for x in row] for row in endpoints(t, rev)]
    left, right = side(True), side(False)
    result = []
    for indices in (range(30,40), range(30)):
        selected = [i for i in indices if LABEL[i] == 0]
        result.append([sum(left[k][i]*right[k][j] for k in selected)/len(selected)
                       for i in range(5) for j in range(5)])
    return result


def table(t, r, h):
    b, c = component_tables(t, r)
    return [(1-h)*x+h*y for x,y in zip(b,c)]


def comparison(r, h, fit):
    # A local calibration of the same reversible CTMC family. All survivals
    # acquire an identical additional reset factor relative to r=.05.
    scale = (-3*(r-D(".05"))).exp()
    fraction = fit/D(".05")
    v = scale*(D(".860708") + D(".038592")*fraction)
    ua, ub = scale*D(".00194")*fraction, scale*D(".00001")
    w = 1-D("2.272")*h
    assert 0 < w < 1 and 0 < min(ua, ub) <= max(ua, ub) < v < 1
    middle = D(".00216")*fraction
    m = [(1-middle)/2, D(0), middle, D(0), (1-middle)/2]
    H = [D(0)]*25
    components = [(w*m[-k], ua, [m[(j-k)%5] for j in range(5)]) for k in range(5)]
    components.append((1-w, ub, [U]*5))
    for mass, u, local in components:
        g = [u*int(j==0)+(v-u)*p+(1-v)*U for j,p in enumerate(local)]
        for i in range(5):
            for j in range(5):
                H[5*i+j] += mass*g[i]*g[j]
    return H


def moment(r,h,fit):
    return sum((p+TOL)**6/(q-TOL)**5 for p,q in zip(table(D(3),r,h),comparison(r,h,fit)))


def upper_bound(m):
    low, high = ALPHA, D(1)
    for _ in range(70):
        mid = (low+high)/2
        if mid**6/ALPHA**5+(1-mid)**6/(1-ALPHA)**5 > m**N+TOL:
            high = mid
        else:
            low = mid
    return high+TOL


def active(t,r,h):
    J = table(t,r,h)
    same, different = J[12]+J[18], J[13]+J[17]
    return same+different, same-different


@lru_cache(None)
def cutoff(m):
    mass = ALPHA*2**m
    for k in range(m+1):
        n = comb(m,k)
        if mass <= n:
            return k, mass/n
        mass -= n


def power_lower(amin,amax,qmax):
    p = D(0)
    for m in range(41):
        k, rand = cutoff(m)
        reject = sum(comb(m,i)*qmax**i*(1-qmax)**(m-i) for i in range(k))
        reject += rand*comb(m,k)*qmax**k*(1-qmax)**(m-k)
        p += comb(N,m)*amin**m*(1-amax)**(N-m)*reject
    return p-TOL


def at_point(h,r):
    a, delta = active(D("2.25"),r,h)
    lower = power_lower(a-TOL,a+TOL,(1+delta/a)/2+TOL)
    return lower, upper_bound(moment(r,h,h))


@lru_cache(None)
def short_coefficients(h):
    # With survival s, active probability A*s^2 + B*s*(1-s) + C*(1-s)^2.
    t = D("2.25")
    left, right = endpoints(t,True), endpoints(t,False)
    b = D(0)
    for k in range(40):
        if LABEL[k] == 0:
            mass = h/6 if k < 30 else (1-h)/2
            b += mass*(2*U)*sum(left[k][j]+right[k][j] for j in (2,3))
    a, delta = active(t,D(0),h)
    c = (2*U)**2
    return a-b+c, b-2*c, c, delta


def box_bound(h0,h1,r0,r1):
    t = D("2.25")
    s0, s1 = (-t*r1).exp(), (-t*r0).exp()
    values, signed = [], []
    for h in (h0,h1):
        a,b,c,d = short_coefficients(h)
        spots = [s0,s1]
        if a and s0 < -b/(2*a) < s1:
            spots.append(-b/(2*a))
        values.extend((a*s+b)*s+c for s in spots)
        signed.extend(d*s*s for s in (s0,s1))
    amin,amax = min(values)-TOL,max(values)+TOL
    delta_max = max(signed)+TOL
    assert delta_max < 0
    qmax = (1+delta_max/amax)/2+TOL
    # The optimal randomized one-sided coin test is more powerful for larger
    # active sample counts (one can always discard one coin). Couple binomials.
    lower = power_lower(amin,amin,qmax)
    fit = (h0+h1)/2
    # For frozen fit, H and J are affine in h. Sum p^6/q^5 is jointly convex.
    # Increasing r independently replaces each endpoint with a uniform label:
    # apply the same channel to driven and to comparison tables at r0.
    upper = upper_bound(max(moment(r0,h0,fit),moment(r0,h1,fit)))
    return lower, upper


def diagnostic_power(t):
    """Return point estimates for the fixed sign rule and sparse-record contributions."""
    t = D(t)
    a, d = active(t, D(".05"), D(".05"))
    q = (1 + d/a)/2
    sparse_prob = sparse_reject = no_boundary = full = D(0)
    for m in range(N+1):
        mass = D(comb(N,m))*a**m*(1-a)**(N-m)
        k, tie = cutoff(m)
        below = sum(comb(m,j)*q**j*(1-q)**(m-j) for j in range(k))
        boundary = comb(m,k)*q**k*(1-q)**(m-k)*tie
        full += mass*(below+boundary)
        no_boundary += mass*below
        if m < 5:
            sparse_prob += mass
            sparse_reject += mass*(below+boundary)
    return a, q, full, sparse_prob, sparse_reject, no_boundary



def report_decimal_bound(x, places, upper):
    """Decimal rounding outwards for a displayed numerical bound."""
    from decimal import ROUND_CEILING, ROUND_FLOOR
    return x.quantize(D(1).scaleb(-places),
                      rounding=ROUND_CEILING if upper else ROUND_FLOOR)


def certificate():
    hstep,rstep = D(".001"),D(".002")
    records = []
    for i in range(20):
        h = D(".04")+i*hstep
        for j in range(25):
            r = D(".05")+j*rstep
            lower,upper = box_bound(h,h+hstep,r,r+rstep)
            records.append((lower-upper,h,r,lower,upper))
    gap,h,r,lower,upper = min(records)
    print(f"{len(records)} cells: minimum gap >= {report_decimal_bound(gap,9,False)}, "
          f"at h=[{h},{h+hstep}], r=[{r},{r+rstep}]; "
          f"short>={report_decimal_bound(lower,9,False)}, long<={report_decimal_bound(upper,9,True)}")
    assert gap > D(".0012")


if __name__ == "__main__":
    for h,r in [(".04",".05"),(".05",".05"),(".06",".08"),(".05",".03"),(".025",".05")]:
        lo, hi = at_point(D(h),D(r))
        print(f"h={h} r={r} short>={report_decimal_bound(lo,7,False)} long<={report_decimal_bound(hi,7,True)}")
    certificate()
    print("Point estimates: t activity q full_power P(M<5) sparse_rejection no_boundary same_label")
    for t in ("1.5","2.25","3"):
        J = table(D(t), D(".05"), D(".05"))
        print(t, *(f"{x:.10f}" for x in (*diagnostic_power(t), sum(J[:5]))))
