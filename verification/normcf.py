import sys; sys.path.insert(0,'.')
from closed import *
mp.mp.dps=40
def Eint(s,n,a,b):
    # int_a^b e^{s y} y^n dy, closed form
    if s==0: return (b**(n+1)-a**(n+1))/(n+1)
    F=lambda y: mp.exp(s*y)*sum((-1)**j*mp.factorial(n)/mp.factorial(n-j)*y**(n-j)/s**(j+1) for j in range(n+1))
    return F(b)-F(a)
def f_closed(m,z,t):
    # f(t)=1/2 (int_t^1 - int_0^t) e^{zx} gt(x-t) dx, gt(y)=sinh y - sum y^{2k-1}/(2k-1)!
    def part(a,b):  # int_a^b e^{zx} gt(x-t) dx with y=x-t
        e=mp.exp(z*t)
        r=e*(Eint(z+1,0,a-t,b-t)-Eint(z-1,0,a-t,b-t))/2
        r-=e*sum(Eint(z,2*k-1,a-t,b-t)/mp.factorial(2*k-1) for k in range(1,m))
        return r
    return (part(t,1)-part(0,t))/2
def I0_closed(m,z):
    # int_0^1 (1-u)(e^{zu}+e^{-zu}) G(u) du, G=gt/2
    tot=0
    for s in (z,-z):
        for sg in (1,-1):   # sinh = (e^u - e^-u)/2
            tot+=sg*(Eint(s+sg,0,0,1)-Eint(s+sg,1,0,1))/4
        tot-=sum((Eint(s,2*k-1,0,1)-Eint(s,2*k,0,1))/mp.factorial(2*k-1) for k in range(1,m))/2
    return tot
def Q_from_parts(m,om,N,C,P,d):
    h=mp.mpf(1)/N; z=I*2*mp.pi*om
    g=[mp.quad(lambda x: mp.exp(z*x)*x**a,[0,1]) for a in range(m-1)]
    ge=(mp.exp(z-1)-1)/(z-1)
    S=sum(C[b]*mp.conj(f_closed(m,z,h*b)) for b in range(N+1))
    return (-1)**m*(I0_closed(m,z)-S-sum(P[a]*mp.conj(g[a]) for a in range(m-1))-d*mp.conj(ge))
if __name__=='__main__':
    for m in [1,2,3]:
        om=0.7;N=10; z=I*2*mp.pi*om
        print('f check',mp.nstr(abs(f_closed(m,z,mp.mpf('0.37'))-fm(m,om,mp.mpf('0.37'))),3), 'I0 check', mp.nstr(abs(I0_closed(m,z)-2*mp.quad(lambda u:(1-u)*mp.cos(2*mp.pi*om*u)*G(m,u),[0,1])),3))
        C,P,d=solve(m,om,N)
        print(m,'Q parts',mp.nstr(Q_from_parts(m,om,N,C,P,d),15),' direct',mp.nstr(norm2(m,om,C),15))
