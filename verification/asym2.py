import sys; sys.path.insert(0,'.')
from normcf2 import *
mp.mp.dps=50
c2=1/(144*mp.sqrt(3))
for om in [mp.mpf('0.3'),mp.mpf('1.0')]:
    k=2*mp.pi*om
    for N in [80,160,320]:
        Q,inf=parts(2,om,N); h=mp.mpf(1)/N
        r=(Q.real-h**4/720-c2*h**5)/h**6
        print(om,N,mp.nstr(r,10),' predicted',mp.nstr((10*k**2-1)/30240,10),flush=True)
