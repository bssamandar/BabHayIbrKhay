import sys; sys.path.insert(0,'.')
from normcf2 import *
mp.mp.dps=60
for m in [2,3]:
    om=mp.mpf('0.05'); vals=[]
    Ns=[40,80,160,320,640]
    for N in Ns:
        Q,inf=parts(m,om,N); h=mp.mpf(1)/N; k=2*mp.pi*om
        Qint=(1-inf['K']/h)/(k**(2*m-2)*(1+k**2))
        vals.append((Q-Qint).real*N**(2*m+1))
    # Richardson assuming expansion c + a h^2 + b h^4 + ...
    T=[vals]
    for p in [2,4,6,8]:
        prev=T[-1]; T.append([(2**p*prev[i+1]-prev[i])/(2**p-1) for i in range(len(prev)-1)])
    for row in T: print(m,[mp.nstr(x,20) for x in row])
    c=T[-1][0]
    print('identify',mp.identify(c,['sqrt(3)']) if m==2 else mp.identify(c,['sqrt(105)','sqrt(3)','sqrt(7)']), flush=True)
