import sys; sys.path.insert(0,'.')
from normcf2 import *
mp.mp.dps=50
# lattice identity check
for m in [1,2,3]:
  for om in [0.3,2.2]:
    for N in [7,30]:
      h=mp.mpf(1)/N; k=2*mp.pi*om; K=Ksimp(m,om,h)
      phi=lambda x: 1/(x**(2*m-2)*(1+x**2))
      S=mp.nsum(lambda j: phi(k+2*mp.pi*j/h),[-mp.inf,mp.inf])
      print('m',m,om,N,'K/h - phi/S =',mp.nstr(K/h-phi(k)/S,5))
