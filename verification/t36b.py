import sys; sys.path.insert(0,'.')
from closed import *
om=0.3;N=10
C,info=closed(3,om,N); h=mp.mpf(1)/N; z=I*2*mp.pi*om; w=mp.exp(z*h); E=mp.exp(h); ez=mp.exp(z); K=info['K']
S1=lambda q: q*(1-N*q**(N-1)+(N-1)*q**N)/(1-q)**2; T=lambda q:(q-q**N)/(1-q)
for l in info['L']:
    mineA=h*S1(l)+(l**N*(E-l)+l*(1-E))/((1-l)*(E-l)); thA=h*(l-l**(N+1))/(1-l)**2+l*(1-E)/((1-l)*(E-l))
    mineB=h*(N*T(l)-S1(l))+(l**(N+1)*(E-1)+l*(1-l*E))/((1-l)*(l*E-1)); thB=h*(l**(N+1)-l)/(l-1)**2+l**(N+1)*(E-1)/((1-l)*(l*E-1))
    print('A',mp.nstr(mineA-thA,5),' B',mp.nstr(mineB-thB,5))
g1=(ez*(z-1)+1)/z**2
mineR=g1-h*K*S1(w)-(K*(E*(ez-w)+w*(1-ez))/((w-1)*(w-E))+((z-1)*ez+1)/(z*(z-1)))
thR=(ez*(z-1)+1)/(4*mp.pi**2*om**2)-K*(h*w*(1-ez)/(1-w)**2+(E*(ez-w)+w*(1-ez))/((w-1)*(w-E)))
print('R mine',mp.nstr(mineR,8),' thesis',mp.nstr(thR,8))
print('g1-cNconst', mp.nstr(g1-((z-1)*ez+1)/(z*(z-1)),8), ' (ez(z-1)+1)/(4pi2om2)=',mp.nstr((ez*(z-1)+1)/(4*mp.pi**2*om**2),8))
print('K terms: mine', mp.nstr(-h*K*S1(w),8),' thesis',mp.nstr(-K*h*w*(1-ez)/(1-w)**2,8))
corr=-((z-1)*ez+1)/(z**2*(z-1))-K*(h*w*(1-ez)/(1-w)**2-ez/(1-w)+(E*(ez-w)+w*(1-ez))/((w-1)*(w-E)))
print('corrected RHS - mine', mp.nstr(abs(corr-mineR),3))
