import sys; sys.path.insert(0,'.')
from closed import *
for om in [0.3,2.2]:
  for N in [10,20]:
    C,info=closed(3,om,N); h=mp.mpf(1)/N; z=I*2*mp.pi*om; w=mp.exp(z*h); E=mp.exp(h); ez=mp.exp(z)
    K=info['K']; L=info['L']; a=info['a']; b=info['b']; R=range(2)
    l2=sum(a[k]*L[k]/(L[k]-1)**2+b[k]*L[k]**(N+1)/(1-L[k])**2 for k in R)
    r2_thesis=-K*w/(w-1)**2+1/z**2; r2_mine=-K*w/(w-1)**2+1/(h*z**2)
    l3=sum(a[k]*(h*(L[k]-L[k]**(N+1))/(1-L[k])**2+L[k]*(1-E)/((1-L[k])*(E-L[k]))) + b[k]*(h*(L[k]**(N+1)-L[k])/(L[k]-1)**2+L[k]**(N+1)*(E-1)/((1-L[k])*(L[k]*E-1))) for k in R)
    r3=-(ez*(z-1)+1)/(4*mp.pi**2*om**2)-K*(h*w*(1-ez)/(1-w)**2+(E*(ez-w)+w*(1-ez))/((w-1)*(w-E)))
    print(om,N,'eq2 thesis',mp.nstr(abs(l2-r2_thesis),3),' eq2 with 1/h',mp.nstr(abs(l2-r2_mine),3),' eq3 thesis',mp.nstr(abs(l3-r3),3))
# Cor 3.5 (omega=0, m=2)
for N in [5,12]:
    h=mp.mpf(1)/N; Cg=solve(2,0,N)[0]; E=mp.exp(h)
    c=(h*mp.cosh(h)-mp.sinh(h))/(h-mp.sinh(h)); l=c+mp.sqrt(c*c-1)
    Kh=(2*E-2-h*E-h)*(l-1)/(2*(E-1)**2*(l+l**(N+1)))
    Ct=[h+Kh*((E-l)*l**b+(1-l*E)*l**(N-b)) for b in range(N+1)]
    Ct[0]=1-h/(E-1)-Kh*(l-l**N); Ct[N]=-1+E*h/(E-1)-Kh*(l-l**N)*E
    print('Cor3.5 N',N,mp.nstr(max(abs(x-y) for x,y in zip(Ct,Cg)),3))
