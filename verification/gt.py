"""Ground truth: solve the Lagrange system (11)-(13) of the paper in high precision."""
import mpmath as mp
mp.mp.dps = 40

def G(m, u):
    u = abs(mp.mpf(u))
    s = mp.sinh(u) - sum(u**(2*k-1)/mp.factorial(2*k-1) for k in range(1, m))
    return s/2

def Gser(m, u):
    # same, accurate for small u: sum_{k>=m} u^(2k-1)/(2k-1)!
    return G(m, u)

def fm(m, om, t):
    kap = 2*mp.pi*om
    g = lambda x: mp.exp(1j*kap*x)*G(m, x-t)
    pts = [0, t, 1] if 0 < t < 1 else [0, 1]
    return mp.quad(g, pts)

def moments(m, om):
    kap = 2*mp.pi*om
    g = [mp.quad(lambda x: mp.exp(1j*kap*x)*x**a, [0, 1]) for a in range(m-1)]
    ge = mp.quad(lambda x: mp.exp(1j*kap*x)*mp.exp(-x), [0, 1])
    return g, ge

def solve(m, om, N):
    h = mp.mpf(1)/N
    n = N+1+(m-1)+1
    A = mp.matrix(n, n); b = mp.matrix(n, 1)
    g, ge = moments(m, om)
    for be in range(N+1):
        for ga in range(N+1):
            A[be, ga] = G(m, h*be-h*ga)
        for a in range(m-1):
            A[be, N+1+a] = (h*be)**a
        A[be, n-1] = mp.exp(-h*be)
        b[be] = fm(m, om, h*be)
    for a in range(m-1):
        for ga in range(N+1):
            A[N+1+a, ga] = (h*ga)**a
        b[N+1+a] = g[a]
    for ga in range(N+1):
        A[n-1, ga] = mp.exp(-h*ga)
    b[n-1] = ge
    x = mp.lu_solve(A, b)
    C = [x[i] for i in range(N+1)]
    return C, [x[N+1+a] for a in range(m-1)], x[n-1]

def norm2(m, om, C):
    """Square of the error-functional norm by formula (9)."""
    N = len(C)-1; h = mp.mpf(1)/N; kap = 2*mp.pi*om
    S1 = sum(C[b]*mp.conj(C[g])*G(m, h*b-h*g) for b in range(N+1) for g in range(N+1))
    S2 = 0
    for b in range(N+1):
        f = fm(m, om, h*b)
        S2 += mp.conj(C[b])*f + C[b]*mp.conj(f)
    I0 = 2*mp.quad(lambda u: (1-u)*mp.cos(kap*u)*G(m, u), [0, 1])
    return (-1)**m*(S1 - S2 + I0)
