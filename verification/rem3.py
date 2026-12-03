import sys; sys.path.insert(0,'.')
from normcf2 import *
mp.mp.dps=90
m=3; om=mp.mpf('0.05'); vals=[]
Ns=[80,160,320,640,1280,2560]
for N in Ns:
    Q,inf=parts(m,om,N); h=mp.mpf(1)/N; k=2*mp.pi*om
    Qint=(1-inf['K']/h)/(k**(2*m-2)*(1+k**2))
    vals.append((Q-Qint).real*N**(2*m+1)); print(N,mp.nstr(vals[-1],40),flush=True)
T=[vals]
for p in [2,4,6,8,10]:
    prev=T[-1]; T.append([(2**p*prev[i+1]-prev[i])/(2**p-1) for i in range(len(prev)-1)])
for row in T: print([mp.nstr(x,40) for x in row])
