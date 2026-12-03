import sys; sys.path.insert(0,'.')
from gt import *
I=mp.mpc(0,1)
def Ksimp(m, om, h):
    k=2*mp.pi*om; w=mp.exp(I*k*h)
    Dm = mp.sinh(h)/(mp.cosh(h)-mp.cos(k*h)) + 2*sum(h**(2*l-1)/mp.factorial(2*l-1)*mp.re(mp.polylog(1-2*l, w)) for l in range(1,m))
    return 2*(-1)**(m-1)/(k**(2*m-2)*(1+k**2)*Dm)
def E(k,l):  # Euler-Frobenius E_k: (1-l)^{k+2}/l (l d/dl)^{k+1} l/(1-l)  -> E0=1,E1=1+l,E2=1+4l+l^2
    return {0:1,1:1+l,2:1+4*l+l**2,3:1+11*l+11*l**2+l**3,4:1+26*l+66*l**2+26*l**3+l**4}[k]
def Ppoly(m,h):
    e=mp.exp
    def P(l):
        br=sum(h**(2*j+1)*(1-l)**(2*m-4-2*j)*E(2*j,l)/mp.factorial(2*j+1) for j in range(m-1))
        return (1-e(2*h))*(1-l)**(2*m-2)-2*(l*(e(2*h)+1)-e(h)*(l**2+1))*br
    return P
def lams(m,h):
    P=Ppoly(m,h)
    # polynomial coefficients via sampling
    deg=2*m-2
    xs=[mp.mpf(j)/3+mp.mpf(1)/7 for j in range(deg+1)]
    V=mp.matrix([[x**i for i in range(deg+1)] for x in xs]); c=mp.lu_solve(V,mp.matrix([P(x) for x in xs]))
    r=mp.polyroots([c[i] for i in range(deg,-1,-1)],maxsteps=200,extraprec=200)
    return sorted([x for x in r if abs(x)<1],key=lambda x:abs(x)), r
def fit(m,om,N):
    h=mp.mpf(1)/N; C,P,d=solve(m,om,N); K=Ksimp(m,om,h); L,_=lams(m,h); w=mp.exp(I*2*mp.pi*om*h)
    L=[mp.re(x) for x in L]
    r=[C[b]-K*w**b for b in range(1,N)]
    n=2*(m-1); rows=list(range(1,1+m-1))+list(range(N-m+1,N))
    A=mp.matrix([[L[k]**b for k in range(m-1)]+[L[k]**(N-b) for k in range(m-1)] for b in rows])
    x=mp.lu_solve(A,mp.matrix([r[b-1] for b in rows]))
    a=[x[k] for k in range(m-1)]; bb=[x[m-1+k] for k in range(m-1)]
    res=max(abs(r[b-1]-sum(a[k]*L[k]**b+bb[k]*L[k]**(N-b) for k in range(m-1))) for b in range(1,N))
    return dict(C=C,K=K,L=L,a=a,b=bb,res=res,h=h,w=w,N=N,om=om,P=P,d=d)
if __name__=='__main__':
    for m in [2,3]:
        for om in [0.3,2.2]:
            F=fit(m,om,16); print(m,om,'residual',mp.nstr(F['res'],4),'lams',[mp.nstr(x,10) for x in F['L']])
    print([mp.nstr(x,8) for x in lams(3,mp.mpf(1)/16)[1]])
