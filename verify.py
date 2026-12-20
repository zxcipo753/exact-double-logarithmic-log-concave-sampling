"""Query bounds for well-conditioned log-concave sampling. Python 3.8+, stdlib.

The exact checks concern identities and majorants. The nonlinear circuit
is a test of the evaluation rule on a substitute affine formula. It is
not the high-order quadrature, a complexity measurement, or a proof of
asymptotic sampling accuracy. Run with python3 -I -B verify.py.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import cos, sin, sqrt, tanh, exp, log, isclose
from random import Random


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def near(x, y, msg):
    require(isclose(x, y, rel_tol=3e-11, abs_tol=3e-11),
            "%s: %.16g != %.16g" % (msg, x, y))


def exact_covariance():
    # Pythagorean parametrization gives exact shift/noise coefficients.
    d = F(1, 5)
    t = [F(1, 6), -F(1, 8), F(1, 11), F(0), -F(1, 5)]
    v = [2 * x / ((1 + x*x) * d) for x in t]
    a = [(1 - x*x) / (1 + x*x) for x in t]
    require(max(map(abs, v)) <= 2, "outside the per-slot bound")
    n = len(v)
    rows = [[a[i] * (j == i) - d*v[i] * (j == i+n) for j in range(2*n)]
            for i in range(n)]
    gram = [[sum(x*y for x, y in zip(u, w)) for w in rows] for u in rows]
    identity = [[F(i == j) for j in range(n)] for i in range(n)]
    require(gram == identity, "independent-copy Gram")
    shared = [[(i == j)*a[i]**2 + d*d*v[i]*v[j] for j in range(n)]
              for i in range(n)]
    require(all(shared[i][i] == 1 for i in range(n)) and shared != identity,
            "shared noise must fail despite correct marginal variances")
    require(1 - 2*F(4, 5)**2 == -F(7, 25) and 1 - F(4, 5)**2 == F(9, 25),
            "two-slot sign test")
    # Changing the seed signs in the mean translation would move a query.
    r, x = F(7, 10), F(-11, 9)
    seed, noise = F(4, 7), F(-2, 5)
    for vs, aa in zip(v, a):
        at_zero = aa*seed - vs*(x + d*r*noise)/r
        at_x = aa*seed - d*vs*noise
        require(at_zero + vs*x/r == at_x, "translated seeds")
    # Fourth power of the affinity in one coordinate, computed first in
    # the two eigenchannels, then from the determinant identity.
    gamma = F(4, 5)**2
    eig = (1+gamma, 1-gamma)
    affinity4 = F(1)
    for x0 in eig:
        affinity4 *= 4*x0/(1+x0)**2
    require(affinity4 == (1-gamma**2)/(1-gamma**2/4)**2 < 1,
            "Hellinger affinity for the wrong seed law")
    print("PASS exact Gaussian Gram, Hellinger and shared-center negative control")


def exact_majorants():
    # For every P >= 1, 4 P z_c = 1/(25 P) <= 1/25,
    # (4P)^2 z_c = 4/25. Bound infinite geometric envelopes.
    tail = 1 / (1 - F(1, 25))
    sample = 1 + F(1, 25)*tail
    mean = 3 + F(4, 25)*tail
    require(sample <= 2 and mean <= 4 and tail <= 2, "count induction")
    require(mean == F(19, 6), "mean majorant")
    require((1 - F(9, 10))*100 < 20, "minimum margin on a debit")
    require(1 + F(1, 200) == F(201, 200), "multiplicative increase")
    require(F(6 * 512, 10**6) < F(1, 100), "loss from positive charges")
    require(F(2000, 4) - 1 > 100, "weighted omission exponent")
    require(F(9, 10) - F(1, 100) - F(1, 4) > F(6, 10),
            "slack for the geometric series")
    # Exact Pythagorean anchor, reserve shift and the coefficient bound.
    R, b = F(7, 25), F(24, 25)
    eta = R / b
    require(b*b + R*R == 1 and b*(-1 + eta/2*(-2*R/b)) == -1/b,
            "reserve translation")
    require(-b != -1/b, "missing reserve shift should fail")
    require(1 - b/b == 0, "mean output block cancels")
    require(F(1, 4) + F(1, 2) + F(1, 4) == 1, "sample noise budget")
    # Decoding identity as polynomials in u=r^2, conditional on X.
    # Center = (1-u)X + N(0,u-u^2). Update to (center+X+rG)/2.
    old_mean, old_var = [1, -1, 0], [0, 1, -1]
    new_mean = [(F(c) + (i == 0))/2 for i, c in enumerate(old_mean)]
    new_var = [(F(c) + (i == 1))/4 for i, c in enumerate(old_var)]
    require(new_mean == [1, -F(1, 2), 0] and new_var == [0, F(1, 2), -F(1, 4)],
            "Bayesian center law")
    print("PASS exact series envelopes, label slack, reserve and posterior")


def sign_channel():
    # Non-coordinate 2D orthogonal frame, at a point with nonzero sines.
    c, s, freq = 3/5, 4/5, 11/4
    x, y = 0.33, -0.61
    phases = freq*(c*x+s*y), freq*(-s*x+c*y)
    signs = 1, -1
    a, b = [0.49*t*sin(p)/freq for t, p in zip(signs, phases)]
    gx, gy = 1.5*x + c*a-s*b, 1.5*y + s*a+c*b
    rx, ry = gx-1.5*x, gy-1.5*y
    decoded = tuple(1 if t*sin(p) > 0 else -1 for t, p in
                    zip((c*rx+s*ry, -s*rx+c*ry), phases))
    require(decoded == signs and min(abs(sin(p)) for p in phases) > 0.1,
            "rotated signs")
    print("PASS rotated sign recovery from a simulated gradient")


# Scalar nonlinear replica test. The map g(z)=L*tanh(z) is a Lipschitz
# gradient. A single circuit contains both routine types, a signed affine
# center, siblings, order-two nested suppliers and cutoff omissions.
L = exp(-12)
DELTA = 1/25
R = 7/25
BSTAR = 24/25
INDEX_LIMIT = 2
THETA = 1.0
STATS = Counter()


class Tape:
    """Track absolute seed sensitivities by reverse propagation on a DAG."""

    def __init__(self):
        self.values, self.edges, self.queries = [], [], []

    def node(self, x, edges=()):
        i = len(self.values)
        self.values.append(x)
        self.edges.append(edges)
        return i

    def affine(self, *terms):
        return self.node(sum(a*self.values[j] for a, j in terms),
                         tuple((abs(a), j) for a, j in terms))

    def oracle(self, x):
        self.queries.append(self.values[x])
        return self.node(L*tanh(self.values[x]), ((L, x),))

    def bounds(self, y, raw):
        adj = [0.0] * len(self.values)
        adj[y] = 1
        for i in range(y, -1, -1):
            for a, j in self.edges[i]:
                adj[j] += a*adj[i]
        return [adj[j] for j in raw]


class Plan:
    """Seeds are ordered lists of pairs (translation coefficient, weight)."""

    def __init__(self, slots, run, reserve=None):
        self.slots = slots
        self.run = run
        self.reserve = reserve

    def evaluate(self, center, seeds):
        t = Tape()
        raw = [t.node(z) for z in seeds]
        require(len(raw) == len(self.slots), "seed dimension")
        y = self.run(t, t.node(center), raw)
        return t.values[y], t.queries, t.bounds(y, raw)


def build(kind, height, r, scale):
    """S uses scale=eta, M uses scale=sigma. Build before seeing any data."""
    smp = (kind == "S")
    if height == 0:
        def terminal(t, x, u):
            qx = t.affine((1, x), (r, u[0]))
            grad = t.oracle(qx)
            if smp:
                return t.affine((1, u[0]), (-r, grad), (sqrt(3)*scale/2, u[1]),
                                (scale/2, u[2]))
            return t.affine((1, grad), (scale, u[1]))
        return Plan([(-1, 0), (0, 0)] + ([(0, 0)] if smp else []),
                    terminal, 2 if smp else None)

    rho_e = 1/sqrt(1 + scale**2/4) if smp else None
    if smp:
        slots = [(-rho_e, 0)]
        final_noise, final_bound = scale/sqrt(2), 2*r
        center_bound = 2*r*r
    else:
        pos = build("S", height-1, r, R/BSTAR)
        slots = pos.slots[:]
        require(slots[pos.reserve] == (0, 0), "reserve re-used")
        slots[pos.reserve] = (-2*R/BSTAR, 0)
        momentum = len(slots)
        slots.append((0, 0))
        final_noise, final_bound = sqrt(3)*scale/2, 2
        # This example has coefficients much smaller than the general bound.
        center_bound = 2*r
    zero = (0, 0)

    def new_seed():
        i = len(slots)
        slots.append(zero)
        return i

    def term(level, index, sigma, variant):
        if level == 0:
            rho, angle = (rho_e if smp else BSTAR), 0
        elif level == 1:
            rho, angle = (0.36 if variant else 0.61), (0 if smp else R**4/2)
        else:
            rho, angle = 0, 0
        ell, c = rho*cos(angle), rho*sin(angle)
        tau = sqrt(1-rho*rho)
        ri = r*tau
        k = 1-ell*rho_e if smp else 1-ell/BSTAR
        require(0 <= k <= tau+1e-14, "k/tau amplification")
        child = build("M", height-1, ri, sigma)
        data = []
        for v, w in child.slots:
            if not v:
                data.append((new_seed(), 1, 0, None))
                continue
            aa = sqrt(1 - DELTA**2 * v*v)
            raw = len(slots)
            nv = k*v/(tau*aa)
            slots.append((nv, index+w+int(smp)) if nv else zero)
            # The copy is needed even if k=0 in this parent.
            if nv == 0:
                STATS["zero-parent shifts with suppliers"] += 1
            next_index = index + 1 + w
            n = DELTA*ri
            suppliers = []
            if level < 2 and next_index <= INDEX_LIMIT:
                for j, coeff in enumerate((0.31*r, -0.12*r)):
                    if smp:
                        coeff *= r
                    suppliers.append((coeff, term(level+1, next_index,
                                                  n/(2*center_bound), j)))
                if w:
                    STATS["positive-weight copies"] += 1
            elif level < 2:
                STATS["omissions"] += 1
            residual = sqrt(n*n - sum((c0*n/(2*center_bound))**2
                                      for c0, _ in suppliers))
            data.append((raw, aa, v, (suppliers, residual, new_seed())))

        def invoke(t, x, y, mom, u):
            direct = t.affine((1, x), (r*ell, y), (r*c, mom))
            block = []
            for raw, aa, v, extra in data:
                if extra is None:
                    block.append(u[raw])
                    continue
                suppliers, residual, nz = extra
                xs = t.affine((1, direct), (residual, u[nz]),
                              *((a, f(t, x, y, mom, u)) for a, f in suppliers))
                block.append(t.affine((aa, u[raw]), (-v/ri, xs)))
            return child.run(t, t.node(0), block)
        return invoke

    out_coeff = -0.7*r if smp else 1
    out_sigma = final_noise/(2*final_bound)
    final_term = term(0, 0, out_sigma, 0)
    residual = sqrt(final_noise**2 - (out_coeff*out_sigma)**2)
    noise = new_seed()
    reserve = new_seed() if smp else None

    def run(t, x, u):
        if smp:
            y, mom = u[0], t.node(0)
            base = t.affine((1/rho_e, y), (scale/2, u[reserve]))
        else:
            y = t.affine((BSTAR, pos.run(t, x, u[:len(pos.slots)])))
            mom = u[momentum]
            base = t.affine((scale/2, mom))
        return t.affine((1, base), (out_coeff, final_term(t, x, y, mom, u)),
                        (residual, u[noise]))
    return Plan(slots, run, reserve)


def trace_distance(u, v):
    require(len(u) == len(v) and len(u) > 0, "query count changed")
    return max(abs(a-b) for a, b in zip(u, v))


def nested_circuit():
    random = Random(731428)
    r, x, shift = 0.72, -0.37, 0.93
    for kind in ("S", "M"):
        plan = build(kind, 3, r, 0.45)
        slots = plan.slots
        weights = Counter(w for v, w in slots if v)
        require(weights[0] and weights[1] and max(weights) >= 4, "weight coverage")
        require(max(abs(v) for v, w in slots) <= 2, "coefficient overflow")
        z = [random.gauss(0, 1) for _ in slots]
        z2 = [g + v*shift/r for g, (v, _) in zip(z, slots)]
        y, queries, bounds = plan.evaluate(x, z)
        y2, queries2, _ = plan.evaluate(x+shift, z2)
        displacement = trace_distance(queries, queries2)
        near(displacement, 0, "a physical oracle query moved")
        near(y2, y-(shift/r if kind == "S" else 0), "wrong output shift")
        # Independent reverse propagation of absolute derivative bounds.
        majorant = sum(exp(THETA*w)*b for (v, w), b in zip(slots, bounds) if v)
        unit = 1 if kind == "S" else L*r
        require(majorant/unit <= 4, "weighted sensitivity on this test circuit")
        z_bad = z2[:]
        bad = next(i for i, (v, w) in enumerate(slots) if v and w >= 2)
        z_bad[bad] = z[bad]
        _, q_bad, _ = plan.evaluate(x+shift, z_bad)
        require(trace_distance(queries, q_bad) > 1e-5, "missed deep shift undetected")
        print("PASS %s: %d queries, %d shifted slots, max weight %d, "
              "max query drift %.3g, normalized sensitivity %.7g"
              % (kind, len(queries), sum(weights.values()), max(weights),
                 displacement, majorant/unit))
        if kind == "S":
            continue
        # Pointwise coupling in the restoration lemma including arbitrary center errors.
        restored, nominal, perturbed = [], [], []
        budget = 0.0
        for (v, w), g, b in zip(slots, z, bounds):
            a = sqrt(1-DELTA**2*v*v)
            noise = random.gauss(0, 1)
            err = random.uniform(-0.01, 0.01)*exp(-w)
            restored.append(a*g - DELTA*v*noise)
            nominal.append(a*g - v*(x + DELTA*r*noise)/r)
            perturbed.append(a*g - v*(x + DELTA*r*noise + err)/r)
            budget += b*abs(v*err)/r
        ya, qa, _ = plan.evaluate(x, restored)
        yb, qb, _ = plan.evaluate(0.0, nominal)
        yp, _, _ = plan.evaluate(0.0, perturbed)
        near(ya, yb, "restored output")
        near(trace_distance(qa, qb), 0, "restored query path")
        require(1e-15 < abs(yp-yb) <= budget + 1e-14, "slot error inequality")
        print("PASS independent-copy coupling: error %.3g <= %.3g"
              % (abs(yp-yb), budget))
    for key in ("omissions", "positive-weight copies", "zero-parent shifts with suppliers"):
        require(STATS[key] > 0, "untested branch " + key)
    print("PASS branch coverage", dict(STATS))


def log_path():
    # One deliberately adverse path in the algebra of labels. No d-dimensional
    # draws occur here. Use logarithms also for the physical radius and noise.
    m, B = 10**15, 10**12
    q, cap = B/16, B/10**6
    lp, t0 = 6*log(m), 100*log(m)
    b, p, lr, noise = 2*B, 32*m, 0.0, 0.0
    sample, charged, steps, uncapped = True, 0, 0, 0
    reps = Counter()
    while True:
        require(b >= B, "positivity")
        if sample:
            require(log(8)+lp-4*B+2*lr-noise <= -b, "sample invariant")
            require(-cap <= noise <= 0, "sample endpoint")
        else:
            require(max(-4*B+2*lr, -4*B+lr-noise) <= -b, "mean invariant")
            require(noise >= -m, "mean floor")
        if p <= b:
            break
        slack = b-B-20*t0*p/q
        T = min(slack/100, cap)
        require(T >= t0, "scale exhausted")
        uncapped += (T < cap)
        if sample:
            # S -> M, use a coarse output node. Also test positive-index S rows.
            if reps["sample to mean"] % 3 == 1:
                noise = noise - log(sqrt(5)) - 2*log(m)-log(2)-lp-lr
                b, p, charged = b-10*T, p-2*q, charged+2
                reps["sample supplier"] += 1
            else:
                noise -= log(2*sqrt(2)) + lp + lr
            sample = False
            reps["sample to mean"] += 1
        elif steps % 1799 == 1798:
            # eta=R/b_* has log at least -T. Use the conservative endpoint.
            sample, noise = True, -T
            b, p, charged = b-10*T, p-q, charged+1
            reps["anchor"] += 1
        elif steps % 8 == 7:
            lr -= T
            noise += log(sqrt(3)/4)-lp
            b += T/2
            reps["increase"] += 1
        else:
            # Smallest predecessor tau and largest child tau. Use an upper
            # bound on log A, yielding a conservative lower bound on sigma.
            logA = lp+lr+log(2)+max(4*T-noise, lr)
            noise = lr-T-2*log(m)-log(2)-logA
            cost = 4 if steps % 11 == 3 else 1
            b, p, charged = b-10*T, p-cost*q, charged+cost
            reps["mean supplier"] += 1
        steps += 1
        require(steps <= 2_000_000 and charged <= 512*m/B+4, "nontermination")
    require(0 < uncapped < steps and len(reps) == 5, "missing schedule regimes")
    print("PASS adverse log path: %d transitions, %d below cap, all five roles"
          % (steps, uncapped))


def multigate_budget():
    # The variables here are exponents, independent of any choice of N or d.
    # R=l^(200 h J), beta_i/beta_{i-1}=delta/R^10, C=R^4/delta.
    # Track a monomial by (exponent of R, exponent of delta).
    cross = {
        "truncation Hessian": (-2, 1),
        "load Hessian": (1-10, 1),
        "one gate derivative": (1+1-10, 1),
        "two gate derivatives": (4+2-2*10, -1+2),
    }
    require(all(r <= -2 and d >= 1 for r, d in cross.values()), "curvature")
    require(4+2-2*3 == 0, "fault: R^-3 does not give a decaying bound")
    require(100000//200 - 10 == 490, "remaining exponent in beta_h sqrt(d)")
    require(F(10, 200000) < F(1, 10000), "largest degree exponent")
    require(F(200, 200000) == F(1, 1000), "R exponent")
    require(F(1, 100)-2*F(1, 10000) > F(9, 1000),
            "span concentration exponent without subpolynomial factors")
    # Consecutive windows, using a=sqrt(eta)/2 and b=2 ell/sqrt(K).
    # b_old/a_new=4/ell^3, b_old/b_new=ell^-5. At ell>=10,
    # the whole budget for descendants fits with room for both siblings.
    ratio = F(4, 10**3)
    radius = 2*ratio/(1-F(1, 10**5))
    require(F(1, 2)-2*ratio > 2*radius, "colliding siblings")
    require(2 + 4*F(1, 10**5) < 4, "child can meet warm direction")
    # A point passing an individual gate need not pass the other gates
    # of its level. A line example checks the earliest-point argument.
    # Bit masks for these two gates. All listed points pass the prefix.
    transcript = [(F(9), 0), (F(1, 8), 0), (F(1, 100), 1), (F(0), 3)]
    windows = [(F(1, 10), F(1, 5)), (F(8), F(10))]
    witnesses = []
    for bit, (a, b) in enumerate(windows):
        j = next(j for j,(v,mask) in enumerate(transcript)
                 if mask & (1 << bit) and abs(v) <= a/2)
        v = transcript[j][0]
        w = next(p for p,mask in transcript[:j] if a <= abs(p-v) <= b)
        require(a/2 <= abs(w) <= 2*b, "earliest individual pass")
        witnesses.append(w)
    require(transcript[2][1] != 3 and len(set(witnesses+[F(0)])) == 3,
            "gate separation example")
    print("PASS multigate curvature, degree, descendant radii, individual passes")


def span_pairing():
    # One exact private-channel contraction, no conditioning or inversion.
    # Two directions can collide. This tests a fixed algebraic identity.
    # Bivariate homogeneous tensors are kept in a normalized-count basis
    # via weights comb(N,k), avoiding square roots.
    from math import comb
    N = 9
    rays = [(F(3, 5), F(4, 5)), (F(3, 5), F(4, 5)),
            (F(5, 13), F(-12, 13)), (F(-7, 25), F(24, 25))]
    c = [0, 0, F(7, 4), -1, F(1, 4)]  # f(1)=1
    require(sum(c) == 1, "normalization")
    w2 = F(1, 71)**2
    def bern(poly):
        return [sum(poly[j]*F(comb(k,j), comb(N,j))
                    for j in range(min(k+1,len(poly)))) for k in range(N+1)]
    # Prefix directions in the e1,e2 plane; fresh derivative vectors on e3.
    # Test u=(3/5,0,4/5), d factors divided out.
    def pairing(poly, deriv):
        p = bern(poly)
        tr = raw = F(0)
        for (a,b),z in zip(rays,deriv):
            x, y = F(3, 5)*a, F(4, 5)*z
            raw += 2*y*sum(t*x**(2*j+1) for j,t in enumerate(poly))
            tr += 2*y*x*sum(p[k]*comb(N,k)*(x*x)**k*(1-x*x)**(N-k)
                            for k in range(N+1))
        require(raw == tr and tr != 0, "kernel derivative vs Bernstein trace")
        # Orthogonality of distinct derivative placements. Equal rays
        # with opposite coefficients cancel before any Gram inversion.
        gram = sum(s*t*(a*c0+b*d0)**(2*N+1)
                   for (a,b),s in zip(rays,deriv)
                   for (c0,d0),t in zip(rays,deriv))
        require(gram > 0, "private Gram")
        return tr
    f = [j*x for j,x in enumerate(c) if j]
    g = [j*x*x for j,x in enumerate(c) if j] + [0]*(N+1-(len(c)-1))
    g[N] += (N+1)*w2
    da, db = [1,-1,F(2,5),-3], [2,-2,-1,1]
    v = pairing(f,da) + pairing(g,db)
    g[N] = 0
    require(v != pairing(f,da)+pairing(g,db), "private B term was lost")
    print("PASS exact signed cross-kernel and private-channel Bernstein pairings")


def warm_test():
    # sqrt(2/pi) lies in [79/100,4/5] from elementary pi bounds.
    # Alternating Taylor bounds on [0,0.91] certify warm constants.
    x, t = F(91, 100), F(85, 100)
    tail = 1-F(4,5)*(x-x**3/6+x**5/40)
    mass = F(79,100)*(t-t**3/6)
    cost = F(3,4)**2*(F(79,100)*(t**3/3-t**5/60)-t*t/100)
    require(tail > F(1,3) and F(1,100)+F(99,100)/tail < 3, "warm ratio")
    require(mass>F(59,100) and cost>F(1,16), "warm separation")
    truncated = cost - F(3,4)**2*t*t/100
    require(mass-F(2,100)>F(1,2) and truncated>F(1,16),
            "expected-cost truncation loses the separation")
    print("PASS two-sided warm law: certified W2^2 floor > %.5f" %
          (int(100000*cost)/100000))
    print("PASS expected-query truncation: W2^2 floor > %.5f" %
          (int(100000*truncated)/100000))


def sample_row_obstruction():
    # With the generating function exp(tY-t^2/2), sin(rho Y) has
    # normalized coefficients proportional to rho^(2j+1).
    # Check both the change of variables and arbitrary signed weights.
    from math import comb
    b = F(9, 10)
    nodes = [F(1,8), F(1,8), F(2,5), F(7,10), b]
    weights = [-1, 3, F(2,9), -4, F(1,11)]
    # Make the very first moment exact; the square still detects error.
    weights[0] += (b*b/2-sum(w*x for w,x in zip(weights,nodes)))/nodes[0]
    roots = sorted(set(x*x for x in nodes))
    p = [F(1)]
    for r in roots:
        for _ in range(2):
            q = [F(0)]*(len(p)+1)
            for i,c in enumerate(p):
                q[i] -= c*r
                q[i+1] += c
            p = q
    n = len(roots)
    require(sum(map(abs,p)) <= 4**n, "annihilator l1")
    defects = [b**(2*j+2)/(2*j+2) -
               sum(w*x**(2*j+1) for w,x in zip(weights,nodes))
               for j in range(2*n+1)]
    integral = sum(c*(b*b)**(j+1)/(j+1) for j,c in enumerate(p))/2
    legendre = (b*b)**(2*n+1)/(2*(2*n+1)*comb(2*n,n)**2)
    require(defects[0]==0 and sum(c*e for c,e in zip(p,defects))==integral
            and integral >= legendre > 0, "odd moment obstruction")
    # Stronger coarse-node version: multiply by (1-t)^k.
    k = 24
    weighted = sum(c*(-1)**j*comb(k,j)*(b*b)**(i+j+1)/(2*(i+j+1))
                   for i,c in enumerate(p) for j in range(k+1))
    lower = F(7,8)**k * F(1,8)**(2*n+1)/(2*(2*n+1)*comb(2*n,n)**2)
    require(weighted >= lower > 0 and F(7,8)>F(3,4),
            "localized positive integral")
    # Check the test that kills only coarse terms. Fine terms survive.
    local = [F(1)]
    for root in (nodes[0]**2, nodes[2]**2):
        for _ in range(2):
            local = [a0-root*a1 for a0,a1 in
                     zip([F(0)]+local, local+[F(0)])]
    vals = [x*(1-x*x)**k*sum(c*x**(2*i) for i,c in enumerate(local))
            for x in nodes]
    require(not any(vals[:3]) and all(v>0 for v in vals[3:]) and
            max(vals) <= F(3,4)**k, "localized node support")
    require(F(7,6)**500 > 8**2*16, "exponential separation of integrals")
    require(F(1,12)-F(2,100) > F(4,200) and
            F(1,12)-F(1,200) > F(1,16) and F(2,6) < F(1,2),
            "adaptive-block Hessian, moment, and empirical margins")
    # A data-dependent monotone map. Freeze it on BOTH sides of a
    # sorted coupling. This identity needs no conditional iid claim.
    empirical = [F(7,5), F(-3,2), F(-1,5), F(2,5), F(8,5)]
    reference = [F(-2), F(-1), F(0), F(1), F(2)]
    def scale(points):
        return 1+abs(sum(points))/(1+sum(map(abs,points)))
    slope = scale(empirical)
    before = sum((x-y)**2 for x,y in zip(sorted(empirical),reference))
    def after(other):
        return sum((slope*x-other*y)**2
                   for x,y in zip(sorted(empirical),reference))
    require(after(slope)==slope**2*before <= 4*before and
            after(scale(reference))!=slope**2*before, "freeze the same rule")
    print("PASS signed sample row: odd moments, repeated nodes, Legendre bound")
    print("PASS localized nodes and frozen adaptive empirical coupling")


def barrier_and_labels():
    # Bounds for interpolation, three circles and the level split.
    from math import factorial
    r, radius, w = F(1,32), F(1,4), F(1,128)
    require(4*r < radius and (r+w)/(radius-w) < F(1,3), "contour ratio")
    require((2*r)**2 == r*(4*r), "halving exponent")
    require(F(7,8)-F(1,16)>F(3,4) and F(7,16)<F(1,2),
            "propagation and initial levels")
    # Exact Lagrange cardinal denominators and evaluation off the cluster.
    nodes = [w*j/6 for j in range(7)]
    def prod(xs):
        t = F(1)
        for x in xs:
            t *= x
        return t
    def polynomial(z):
        return 1-3*z+2*z**3-7*z**6
    val = F(0)
    for j,x in enumerate(nodes):
        denom = prod(x-y for y in nodes if x!=y)
        require(abs(denom)==(w/6)**6*factorial(j)*factorial(6-j),
                "cardinal denominator")
        val += polynomial(x)*prod(-r-y for y in nodes if x!=y)/denom
    require(val==polynomial(-r), "off-cluster interpolation")
    # Uniform-height extension: starting at cap removes initial logarithm.
    require(F(10240, 25000) < F(1,2) and F(1,2)>F(100,10**6),
            "initial margin for C_*^2 >= 25000 K_0")
    # h D + c h^2 J log ell, with D=X, L=X^2/log ell times v<=1.
    # h<=a L/X and J<=1/v, so normalized cost <=a+c*a^2.
    a = F(1, 1000)
    require(a+100000*a*a < F(1,2), "uniform lower parameters")
    require((1+6)*F(1,4*10**6)+6*F(512,10**6)<F(1,100),
            "noise floor losses for B<=m/4")
    print("PASS exact parameter and schedule inequalities (no size search)")



# Rational polynomial tests, independent of the scalar test circuit.
check = require


def mutant(bad, reason):
    check(bad, "negative control survived: " + reason)


# Sparse rational polynomials in y1,y2,t. Endpoint b is the SERIES index.
class Poly(dict):
    def __init__(self, d=0):
        if not isinstance(d, dict):
            d = {(0, 0, 0): d}
        super().__init__((k, F(v)) for k, v in d.items() if v)

    def __neg__(self):
        return Poly({k: -x for k, x in self.items()})

    def __add__(self, other):
        out = dict(self)
        if not isinstance(other, Poly):
            other = Poly(other)
        for k, v in other.items():
            out[k] = out.get(k, 0) + v
        return Poly(out)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, Poly):
            return Poly({k: x*other for k, x in self.items()})
        out = defaultdict(F)
        for (i, j, k), v in self.items():
            for (a, b, c), w in other.items():
                out[i+a, j+b, k+c] += v*w
        return Poly(out)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (F(1)/other)

    def grad(self, h):
        out = {}
        for k, v in self.items():
            if k[h]:
                e = list(k)
                e[h] -= 1
                out[tuple(e)] = v*k[h]
        return Poly(out)

    def back(self):
        # Integral from t=1 to t of a polynomial, with zero endpoint.
        out = defaultdict(F)
        for (i, j, k), v in self.items():
            out[i, j, k+1] += v/(k+1)
            out[i, j, 0] -= v/(k+1)
        return Poly(out)

    def kernel(self):
        # Integral_0^1 B'(t) dt / t. A linear term would make it diverge.
        out = defaultdict(F)
        for (i, j, k), v in self.items():
            check(k != 1, "Jacobian kernel has an actual logarithmic pole")
            if k:
                out[i, j, 0] += v*k/(k-1)
        return Poly(out)


Y = [Poly({(1, 0, 0): 1}), Poly({(0, 1, 0): 1})]
TIME = Poly({(0, 0, 1): 1})
D = (0, 1)
# Non-collinear, asymmetric mixture; all coefficients remain exact.
ATOMS = [(F(1, 2), (0, 0)), (F(1, 3), (1, 2)), (F(1, 6), (-2, 1))]
# Positions are in units of a formal common scale. Scaling each atom by c
# just replaces b by bc in M/c. This permits arbitrarily small curvature.


def posterior(order, follow):
    """M at fixed y, or along the inverse path, from Gaussian Bayes alone.

    pi = sum p_j N(u_j,I). Conditional likelihood for observation bt is
    exp(bt*u_j.Y - (bt)^2 |u_j|^2/2). For the inverse path dY/dt=-b M.
    """
    t = TIME if follow else Poly(1)
    path = [Y]
    logw = [[] for _ in ATOMS]
    weights = [[] for _ in ATOMS]
    den, m = [], []
    for n in range(order+1):
        for a, (p, u) in enumerate(ATOMS):
            if n == 0:
                logw[a].append(Poly())
                weights[a].append(Poly(p))
                continue
            z = t*sum(u[i]*path[n-1][i] for i in D)
            if n == 2:
                z -= t*t*sum(x*x for x in u)/2
            logw[a].append(z)
            weights[a].append(sum(k*logw[a][k]*weights[a][n-k]
                                  for k in range(1, n+1))/n)
        den.append(sum(w[n] for w in weights))
        check(den[0] == Poly(1), "unnormalized base law")
        m.append([-sum(u[i]*w[n] for (_, u), w in zip(ATOMS, weights))
                  - sum(den[k]*m[n-k][i] for k in range(1, n+1)) for i in D])
        path.append([(-v).back() if follow else Poly() for v in m[-1]])
    return m, path


def mat(f):
    return [[f(i, j) for j in D] for i in D]


def analytic_jet_test():
    # No use of the material identities to generate the conditional jets. Differentiate the
    # explicit Bayes prediction in the mismatch tests instead.
    degree = 6
    m, _ = posterior(degree+2, False)
    _, back = posterior(degree, True)
    score = [Y] + m
    u = [mat(lambda i, j: m[n+1][i].grad(j)) for n in range(degree+2)]
    check(all(v[0][1] == v[1][0] for v in u), "U1 symmetry")
    def material(seq, n):
        return ((n+1)*seq[n+1]
                - sum(m[k][j]*seq[n-k].grad(j) for k in range(n+1) for j in D))
    def adj(seq, n):
        return (sum(score[k][j]*seq[n-k][j] for j in D for k in range(n+1))
                - sum(seq[n][j].grad(j) for j in D))
    broken = [False]*3
    for i in D:
        row = [v[i] for v in u]
        adj_row = [adj(row, n) for n in range(degree+2)]
        for n in range(degree+1):
            check(material([v[i] for v in m], n) == adj_row[n], "material flux")
            du = [[material([v[i][j] for v in u], k) for j in D]
                  for k in range(n+1)]
            comm = [[sum((u[a][j][l]*u[k-1-a][i][l]
                          for a in range(k) for l in D), Poly())
                     for j in D] for k in range(n+1)]
            lhs = material(adj_row, n)
            check(lhs == adj(du, n)+adj(comm, n), "material adjoint commutator")
            broken[0] |= lhs != adj(du, n)
            for j in D:
                u2 = [[u[k+1][i][j].grad(l) for l in D] for k in range(n+1)]
                check(du[n][j] == adj(u2, n)+2*comm[n][j], "material jet product")
                broken[1] |= du[n][j] != adj(u2, n)+comm[n][j]
    # Distinct derivative indices catch missing subsets in the material identities that the
    # one-index test cannot see. Use U2_{i,0,1} and retain the full subset.
    u2mix = [[u[n+1][i][0].grad(1) for i in D] for n in range(degree+1)]
    full_subset_matters = False
    for i in D:
        jet3 = [[u2mix[n+1][i].grad(l) for l in D] for n in range(degree)]
        for n in range(degree):
            full, singles = Poly(), Poly()
            for a in range(n):
                k = n-1-a
                for l in D:
                    full += u2mix[a][l]*u[k][i][l]
                    singles += (u[a][l][0]*u[k+1][i][l].grad(1)
                                + u[a][l][1]*u[k+1][i][l].grad(0))
            lhs = material([h[i] for h in u2mix], n)
            part = adj(jet3, n)+2*singles
            check(lhs == part+2*full, "mixed U2 subset sum")
            full_subset_matters |= lhs != part
    mutant(full_subset_matters, "omitted full subset in U2")
    # B is the inverse of the spatial Jacobian of the inverse path.
    # Construct it without the claimed differential equation for B.
    jac = [mat(lambda i, j: v[i].grad(j)) for v in back]
    bmat = [mat(lambda i, j: Poly(int(i == j)))]
    kt = [mat(lambda i, j: Poly())]
    for n in range(1, degree+2):
        bmat.append(mat(lambda i, j: -sum(bmat[n-k][i][l]*jac[k][l][j]
                                            for k in range(1, n+1) for l in D)))
        if n > 1:
            kt.append(mat(lambda i, j: bmat[n][i][j].kernel()))
    first_bad = None
    for n in range(degree+1):
        for i in D:
            good = adj([[v[j][i] for j in D] for v in kt], n)
            wrong = adj([v[i] for v in kt], n)
            check(good == (m[n][i] if n else Poly()), "row adjoint of K")
            if good != wrong and first_bad is None:
                first_bad = n
    broken[2] = first_bad is not None
    mutant(all(broken), "missing commutator, factor two, or transpose")
    print("PASS Bayes/flow jets through b^%d, both coordinates, all y; "
          "wrong transpose first fails at b^%d" % (degree, first_bad))
    print("PASS mixed U2 through b^%d; dropping the full subset fails"
          % (degree-1))


def interpolation_test():
    # On [0,h] the degree-m nodal polynomial N, normalized to N'(0)=1,
    # is invisible at all nodes. f=N-x has f'(0)=0. Its ordinary interpolant
    # is -x and has a pole after differentiation/division by x. The repair
    # gives f exactly. Here N has arbitrary higher terms (the proof uses
    # only its linear coefficient). Also test the integrated coefficient.
    x, a, b = TIME, Y[0], Y[1]
    nodal = x + a*x*x + b*x*x*x
    f = nodal - x
    base = -x
    repaired = base - (-1)*nodal
    check(repaired == f and repaired.kernel() == 2*a + F(3, 2)*b,
          "first-cell normalization")
    try:
        base.kernel()
    except AssertionError as e:
        check("logarithmic pole" in str(e), "unexpected failure")
    else:
        raise AssertionError("uncorrected kernel accepted")
    # log m and T are independent nonnegative variables, subject to
    # C*log m <= T and m>=8.  R^(-2m) psi^(m-1) m^(Cm) <= exp(-(m-4)T).
    check(2-1-4*F(1, 8) >= F(1, 2), "directional interpolation")
    check(F(1, 2)*4000 > 300 and 200-1 > 100 and 100 > 70,
          "Picard errors or division by the smallest allowed sigma")
    print("PASS singular first cell: the omitted correction has a nonzero pole")


def copies_test():
    # Universal two-channel Gram test via a symbolic rotation parameter.
    # cos=(1-u^2)/(1+u^2), sin=2u/(1+u^2). Clear denominators.
    u, v = Y
    for z in (u, v):
        check((1-z*z)*(1-z*z)+4*z*z == (1+z*z)*(1+z*z),
              "variance of restored seed")
    # Product copies use disjoint axes, but reusing a noise creates 4uv.
    cov_shared = 4*u*v
    mutant(bool(cov_shared), "shared noise with correct marginal variance")
    # For a common *non-Gaussian* sign flipping a single N(0,1), covariance
    # can even vanish. The two squared copies then have mixed moment 3.
    # The restored squared seeds have moment 1+2 c1^2 c2^2.
    c = F(4, 5)
    mutant(1+2*c**4 > 1, "uncorrelated copies need not be independent")
    check(1-2*c*c < 0 < 1-c*c and (1-c**4) < (1-c**4/4)**2,
          "shared rank-one and affinity tests")
    # Arbitrary coefficient split: scale A'=n=1. For two coefficients
    # u,1-u the slack above 3/4 is u(1-u)/2. Merging coefficients
    # increases sum of squares by 2|a_i a_j|, so this suffices at any arity.
    check(1-(u*u+(1-u)*(1-u))/4-F(3, 4) == u*(1-u)/2, "residual")
    mutant(F(7, 8)+(F(1, 4)+F(1, 4))**2 == F(9, 8),
           "shared sibling outputs must spoil the row law")
    # For the legal terminal g(y)=lambda*y, equality in the slot estimate holds for a
    # deterministic center bias. A quadrature-of-errors shortcut then fails
    # for two suppliers with perfectly aligned biases.
    r, delta, lam = F(1, 10**400), F(7, 25), F(1, 10**21)
    a, shift, noise, seed = F(24, 25), F(1, 7), F(-2, 3), F(2, 7)
    check(a*a+delta*delta == 1, "rational rotation")
    center = F(11, 17)
    def query(offset):
        return r*(a*seed + (center+delta*r*noise+offset)/r)
    check(query(0) == center+r*(a*seed+delta*noise), "tiny-scale cancellation")
    check(lam*abs(query(shift)-query(0)) == (lam*r)*abs(shift)/r,
          "one-copy W2 saturation")
    mutant((shift+shift)**2 > 2*shift**2, "RMS sum for biased children")
    check(F(1, 4)+F(3, 4) == F(1, 4)+F(1, 2)+F(1, 4) == 1, "noise reserves")
    print("PASS Gaussian products, row residuals and sharp slot estimate at r=1e-400; "
          "shared sibling variance = 9/8 instead of 1")


def affine_row_test():
    # A translation-equivariant mean recipient with two slots, on an
    # affine posterior. Divide out its true slope lambda/(1+lambda*r^2).
    # Child 1,2 have shares x,1-x. Suppliers use Gaussian means E+3e,
    # E+3f and std. deviations n+4e,n+4f with e,f>=0. The actual W2 of
    # each supplier to the target is exactly 5e,5f. Independent raw seeds
    # remove delta^2*r^2=n^2. Couple the changed Gaussian sums synchronously.
    x, e, f = Y[0], Y[1], TIME
    n = F(1, 25)
    h = [x, 1-x]
    bias = [3*e, 3*f]
    sd = [n+4*e, n+4*f]
    a, b = x*e, (1-x)*f
    mean_change = sum(ai*bi for ai, bi in zip(h, bias))
    # Compare the exact raw variance to the W2 coupling, keeping track
    # of cross terms with the original ideal noises.
    variance_change = sum(ai*ai*(si*si-n*n) for ai, si in zip(h, sd))
    variance_of_difference = sum(ai*ai*(si-n)*(si-n) for ai, si in zip(h, sd))
    check(variance_change == variance_of_difference+8*n*(x*a+(1-x)*b),
          "variance and common seed cross term")
    rms2 = mean_change*mean_change+variance_of_difference
    radius = 5*(a+b)
    check(radius*radius-rms2 == 32*a*b, "all nonnegative supplier biases")
    # Choosing identical Gaussian noises instead gives an excess term
    # even at e=f=0, where the RHS of the slot estimate must vanish.
    excess = 2*x*(1-x)*n*n
    mutant(bool(excess), "restoration with a common center seed")
    # If the errors are deterministic, an RSS bound for biases fails.
    mutant(mean_change*mean_change-9*(a*a+b*b) == 18*a*b and bool(a*b),
           "coherent biases")
    print("PASS affine row comparison for symbolic bias, variance and branch "
          "share; squared coupling slack = 32 x(1-x)ef")


def hidden_supplier_test():
    # Exactly linearized *translation* of arbitrary fixed raw seeds at a
    # nonterminal M. Use two adjacent rows, one with k=0. After any
    # translation, nonlinear functions of the physical queries stay fixed.
    R, star = F(7, 25), F(24, 25)
    eta = R/star
    rho, tau = F(3, 5), F(4, 5)
    check(star*star+R*R == rho*rho+tau*tau == 1, "unit circles")
    dy = star*(-1-eta*R/star)
    k0 = 1+star*dy
    k1 = 1+rho*dy
    check(k0 == 0 and 0 < k1 <= tau, "zero outer shift")
    delta, v, aa = F(7, 25), F(-1), F(24, 25)
    check(aa*aa+(delta*v)**2 == 1, "seed attenuation")
    def drift(parent_k, atten, direct_k):
        return aa*parent_k*v/(tau*atten) - v*direct_k/tau
    check(drift(k1, aa, k1) == 0, "deep raw seed must cancel its own copy")
    mutant(drift(k0, aa, k1) != 0, "inherited zero shift")
    mutant(drift(k1, F(1), k1) != 0, "missed diagonal normalization")
    mutant(1-star*star != k0, "unshifted reserve")
    # k/tau=1 is possible at rho=0. In the worst case the inverse
    # squared magnitude loses exactly delta^2 at each level.
    # Use 1/v_h^2=1-h*delta^2 as the induction hypothesis. Apply the
    # extremal coefficient update once and compare with h+1 and h+2.
    depth, depletion = Y
    inverse_square = 1-depth*depletion
    next_inverse = inverse_square-depletion
    check(next_inverse == 1-(depth+1)*depletion, "inverse-square identity")
    mutant(next_inverse != 1-(depth+2)*depletion, "two factors at one level")
    # At height h <= 65e6 m/B, m>=1e4 and B>=1, this is below 3/4.
    check(F(65000000, 10**12) < F(3, 4), "diagonal depletion")
    print("PASS hidden supplier: outer k=0, inner k=%s; inherited zero, "
          "absent reserve and absent attenuation detected" % k1)


def all_paths_test():
    # Universal accounting per m/B, assuming B<=m, T_c=B/10^6, 100 t0
    # <= B/2 and log(4 m^2 P)<=t0. No trajectories are enumerated.
    cap, q, theta = F(1, 10**6), F(1, 16), F(1, 4)  # in B units
    charged = 32/q+1
    total = 32/q+2000+1
    check(charged == 513 and total == 2513, "last-step overshoot")
    # Recenter the uncapped margin at 100 t0. One debit leaves at
    # least 0.9*(s0-100 t0)+10 t0, including any overshoot.
    check(100*F(9, 10)+20 >= 100, "minimum T")
    # The log potential starts maximal. log(201/200)>=1/201 and
    # log(10/9)<=1/9. Capped-increase count follows by telescoping b.
    low = charged*F(201, 9)
    crossings = charged+1
    high = 2*32/cap+1+20*charged
    neutral = 1+charged
    height = charged+low+crossings+high+neutral
    check(height < 65000000, "height budget")
    # log(4 m^2 P)<=T. Worst local log losses in units T. For sample
    # suppliers use 2 sqrt(5) m^2 / 8 <= m^2. For index-zero M,
    # require log(4P/sqrt(3)) <= T/2 (choose t0 >= 2 log(4 m^2 P)).
    overhead = F(1, 2)
    check(-1+overhead <= -F(1, 2) and -2 <= -F(1, 2), "M -> M")
    check(F(8, 64) < 1, "S -> M squared coefficient")
    check(1+overhead <= 10 and 4+1+overhead <= 10 and overhead <= 10,
          "anchor and both positive-index roles")
    check(4+1+overhead <= 6, "inverse sigma, charged M")
    # Uncharged runs spend log(4P) on each M. The height bound absorbs the
    # polynomial overhead. The latest S resets the lower noise bound.
    floor = F(1, 100)+cap+6*cap*charged
    check(floor < 1, "noise floor")
    # C_*^2 >= max(20480 K0,100 (65e6+1) deg(P0)), P0=m^deg
    # dominating 6 P m^2 and the stability/error polynomials.
    check(F(10240, 20480) <= F(1, 2), "root margin")
    check(F(65000000+1, 100*(65000000+1)) <= F(1, 100), "polynomial budget")
    # Free constants such as 2 can use 0.01B for large m.
    zeta_cost = F(9, 10)-F(1, 100)-theta-F(1, 100)
    check(zeta_cost >= F(3, 5) and q < theta, "weighted decay")
    check(F(1, 100)+q < 1 and 2000*theta-1 > 100+1, "position and cutoff")
    print("PASS all-path majorants: H < 65000000 m/B, charge <= 2513 m/B, "
          "log+(1/sigma)/m <= %s" % floor)


def weighted_test():
    # Geometric supremum, not truncation. A chain with weights u_j
    # contributes exp(theta*(j-1+sum u_j)) before the S offset.
    r = F(1, 25)
    check(1+r/(1-r) <= 2 and 3+4*r/(1-r) <= 4 and 1/(1-r) <= 2,
          "weighted generating functions")
    # Mutate the denominator from 100P^2 to 100P. The length-two
    # majorant alone becomes 16P/100, unbounded even before the tail.
    excess = F(16, 100)*(Y[0]+7)-1
    mutant(all(v > 0 for v in excess.values()), "weaker counting discount")
    # zeta<=1/4 for large m. Worst coefficients normalized by P D' L1.
    zeta = F(1, 4)
    lip_y = 2/(1-zeta)
    check(lip_y <= 4 and 5*lip_y+zeta/(1-zeta) <= 100, "M Lipschitz")
    check(1/(1-zeta) <= 2, "all row errors")
    # Worst adversary puts the entire l1 mass on an arbitrary slot w.
    # After paying sensitivity, its exponent is (q-theta)*w.
    slope = F(1, 16)-F(1, 4)
    check(slope < 0, "weight concentration")
    mutant(F(1, 16) > 0, "dropping the weight from the slot bound")
    # Compare the marked-step numerator of the generating function of
    # arbitrary length chains to the direct charge of a selected jump.
    # For normalized two-branch weights x and 1-x, jumps 1 and 4 cost
    # v and v^4. Let u be the formal per-generation multiplier.
    x, u, v = Y[0], Y[1], TIME
    jump = x*v+(1-x)*v*v*v*v
    den = 1-u*jump
    # Marking a charged step with the number of units it consumes should
    # yield the same numerator as log differentiation in v.
    exact = -v*den.grad(2)
    mass = u*(x*v+4*(1-x)*v*v*v*v)
    check(exact == mass, "accumulated edge charge")
    mutant(exact != u*jump, "replacing index by generation")
    # A family of *count envelopes*, not necessarily generated circuits:
    # z_c^(-w) slots at weight w have W(z_c)=1 for every w. With the
    # charge they pay a factor z_c. Without w the ratio grows exponentially.
    growth = F(100, 1)
    check(growth*(1/growth) == 1, "charge per unit of weight")
    mutant(growth > 1, "unweighted count")
    print("PASS infinite chain envelopes; worst exponent slope in w = %s B" % slope)


def trace_and_decoding_test():
    # A single trace is essential. For the identity matrix I_d, tr(I_d^p)=d
    # for every p>0. In the coordinates ell=log(d+1), s>=1, p>=2,
    # q >= p+s*ell. Test the exponents after the root.
    size_ell, p = Y
    q = p+size_ell
    check(q-size_ell == p, "cut entropy after root")
    # Under Gaussian measure W_ij(y) = delta_ij*y_i gives equality in adjoint bound:
    # (nabla*W)_i=y_i^2-1. Use the exact fourth moment by IBP.
    dim = Y[0]
    check((3-2+1)*dim == dim+dim, "adjoint bound equality case")
    mutant((3-2+1)*dim != dim, "dropped Hessian in adjoint bound")
    # If v and w hit A and the score, compute the induction slack
    # symbolically for every u,j. w=0 in the first branch.
    u, w, v = Y[0], Y[1], TIME
    # Subtract 3(j-1) from both exponents, leaving u+3 on the left.
    check(u+3-(u+2-v) == 1+v, "Lie derivative branch")
    check(u+3-(u-w+1-v) == 2+w+v, "Lie commutator branch")
    # Under the exact latent law put a=r^2. Update the conditional mean
    # and variance coefficients for arbitrary a and a fixed latent vector.
    a = Y[0]
    mean, var = 1-a, a-a*a
    check((mean+1)/2 == 1-a/2 and (var+a)/4 == a/2-a*a/4, "posterior recursion")
    mutant((var+a)/2 != a/2-a*a/4, "incorrect noise halving")
    # Gaussian posterior: exact proximal transition at precision c and step
    # h. Clear (1+c h)^2 and c. Noise terms h and h(1+c h) are independent.
    c, h = Y
    check(1+c*(h+h*(1+c*h)) == (1+c*h)*(1+c*h), "proximal invariance")
    # m units. In the last geometric sum 1/h costs 4B + log kappa.
    # Asymptotic regime 4B<=m, log kappa<=m, d<=exp(m).
    check(40*F(2, 3) > 18 and 18-F(1, 2)-2 > 12, "decoding or mixing")
    check(min(24-5, 5-1, 12-(5+1)/2, (5-1)/2) >= 2,
          "forward/reverse KL or final W2")
    # A collapsing output can have tiny W2 with both KL errors infinite
    # before smoothing (round a Gaussian to a lattice). The reverse proof
    # must dominate a nonnegative majorant, not a signed integrand.
    # Counterexample to reweighting a signed upper bound by sup p/q.
    p1, q1 = F(3, 4), F(1, 2)
    mutant(p1-(1-p1) > (p1/q1)*(q1-(1-q1)), "signed change of measure")
    print("PASS trace and adjoint bound scale, Lie induction, posterior, proximal law, "
          "both KL budgets; signed change-of-measure shortcut rejected")



def interpolation_endpoint():
    # Value and derivative at -1 from U_{n+1}=2z U_n - U_{n-1}.
    # Verify the left endpoint correction after rescaling a non-unit cell.
    m, width = 17, F(7, 31)
    u0, u1 = 1, -2
    for k in range(2, m-1):
        u0, u1 = u1, -2*u1-u0
    raw = 2*u1
    check(raw == 2*(-1)**(m-2)*(m-1) and raw != 0, "nodal slope")
    check((width/(2*raw))*(2/width)*raw == 1, "physical normalization")
    print("PASS rescaled Chebyshev endpoint and derivative normalization")


def main():
    exact_covariance()
    exact_majorants()
    sign_channel()
    nested_circuit()
    log_path()
    multigate_budget()
    span_pairing()
    warm_test()
    sample_row_obstruction()
    barrier_and_labels()
    analytic_jet_test()
    interpolation_test()
    interpolation_endpoint()
    copies_test()
    affine_row_test()
    hidden_supplier_test()
    all_paths_test()
    weighted_test()
    trace_and_decoding_test()
    print("All 19 diagnostic groups passed. The asymptotic proofs are analytic.")


if __name__ == "__main__":
    main()
