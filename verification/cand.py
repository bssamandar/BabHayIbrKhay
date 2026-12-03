import sys; sys.path.insert(0,'.')
from normcf2 import *
mp.mp.dps=50
for m in [1,2,3]:
  for om in [0.3,2.2]:
    for N in [10,20,40,80]:
        Q,inf=parts(m,om,N); h=mp.mpf(1)/N; k=2*mp.pi*om; K=inf['K']
        cand=(-1)**(m-1)*(1-K/h)/(k**(2*m-2)*(1+k**2))
        print(m,om,N,'Q',mp.nstr(Q.real,10),'cand',mp.nstr(cand,10),'Q-cand',mp.nstr((Q-cand).real,6),' (Q-cand)/h^(2m+1)',mp.nstr((Q-cand).real*N**(2*m+1),8))
