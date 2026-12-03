import sys; sys.path.insert(0,'.')
from normcf import *
def gs(r,N,j):
    # S_j(r)=sum_{beta=1}^{N-1} beta^j r^beta, closed via Phi-type formula: use (r d/dr)^j of (r-r^N)/(1-r)
    if abs(r-1)<mp.mpf(10)**(-30): return sum(mp.mpf(b)**j for b in range(1,N))
    x=mp.mpf(0)+r
    f=lambda y:(y-y**N)/(1-y)
    # explicit derivative via mpmath diff on analytic fn (exact up to precision) -> for formula display we use closed Eulerian form
    return sum(mp.mpf(b)**j*r**b for b in range(1,N))  # finite sum; closed form given in paper text
def parts(m,om,N):
    h=mp.mpf(1)/N; z=I*2*mp.pi*om; w=mp.exp(z*h); E=mp.exp(h); ez=mp.exp(z)
    C,info=closed(m,om,N) if m>1 else (closed(1,om,N),None)
    if m==1: K=Ksimp(1,om,h); L=[];a=[];b=[]
    else: K=info['K'];L=info['L'];a=info['a'];b=info['b']
    def T(q): # sum C_beta q^beta
        return C[0]+C[N]*q**N+K*gs(w*q,N,0)+sum(a[k]*gs(L[k]*q,N,0)+b[k]*L[k]**N*gs(q/L[k],N,0) for k in range(len(L)))
    def M(j):
        return C[N]+h**j*(K*gs(w,N,j)+sum(a[k]*gs(L[k],N,j)+b[k]*L[k]**N*gs(1/L[k],N,j) for k in range(len(L)))) + (C[0] if j==0 else 0)
    g=[Eint(z,al,0,1) for al in range(2*m)]
    ge=(mp.exp(z-1)-1)/(z-1)
    Ap=(mp.exp(z+1)+1)/(4*(z+1)); Am=-(mp.exp(z-1)+1)/(4*(z-1))
    kap=2*mp.pi*om; B=(-1)**m/(kap**(2*m-2)*(1+kap**2))
    c={}  # coefficient of t^j in f
    for k in range(1,m):
        n=2*k-1
        for al in range(n+1):
            j=n-al; c[j]=c.get(j,0)+((-1)**al*g[al]/(2*mp.factorial(al))+1/z**(al+1))/mp.factorial(j)
    Te=T(E); Tw=T(1/w); Ms=[M(j) for j in range(2*m)]
    SCf=mp.conj(Ap)*ge+mp.conj(Am)*Te+B*Tw+sum(mp.conj(c[j])*Ms[j] for j in c)
    # d from coefficient of e^{-h beta}
    # u(t_beta)=sum C g(h gamma - t) ... general: compute u at beta=0, N, 1 using sums
    def sumg(tt): # sum_gamma C_gamma * g(h gamma - tt), g(y)=1/2(sinh y - sum y^{2k-1}/(2k-1)!)
        s=(mp.exp(-tt)*Te-mp.exp(tt)*ge)/4
        for k in range(1,m):
            n=2*k-1
            s-=sum(mp.binomial(n,j)*Ms[j]*(-tt)**(n-j) for j in range(n+1))/(2*mp.factorial(n))
        return s
    def fcl(tt): return Ap*mp.exp(-tt)+Am*mp.exp(tt)+B*mp.exp(z*tt)+sum(c[j]*tt**j for j in c)
    gfun=lambda y:(mp.sinh(y)-sum(y**(2*k-1)/mp.factorial(2*k-1) for k in range(1,m)))/2
    u0=sumg(0)-fcl(0)
    u1=-sumg(1)-fcl(1)
    uh=sumg(h)+2*C[0]*gfun(h)-fcl(h)
    # -u = P + d e^{-t}
    if m==1: d=-u0; P=[]
    elif m==2:
        A=mp.matrix([[1,1],[1,mp.exp(-1)]]); x=mp.lu_solve(A,mp.matrix([-u0,-u1])); P=[x[0]]; d=x[1]
    else:
        A=mp.matrix([[1,0,1],[1,1,mp.exp(-1)],[1,h,mp.exp(-h)]]); x=mp.lu_solve(A,mp.matrix([-u0,-u1,-uh])); P=[x[0],x[1]]; d=x[2]
    Q=(-1)**m*(I0_closed(m,z)-SCf-sum(P[al]*mp.conj(g[al]) for al in range(m-1))-d*mp.conj(ge))
    return Q,dict(P=P,d=d,Te=Te,Tw=Tw,Ms=Ms,K=K)
if __name__=='__main__':
    for m in [1,2,3]:
        for om in [0.3,2.2]:
            N=12; Q,inf=parts(m,om,N); C,P,d=solve(m,om,N)
            print(m,om,'Q',mp.nstr(Q.real,15),'direct',mp.nstr(mp.re(norm2(m,om,C)),15),'|dP|',[mp.nstr(abs(x-y),3) for x,y in zip(inf['P'],P)],'|dd|',mp.nstr(abs(inf['d']-d),3))
