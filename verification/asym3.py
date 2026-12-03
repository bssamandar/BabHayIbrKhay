import sys; sys.path.insert(0,'.')
from normcf2 import *
mp.mp.dps=60
s=mp.sqrt(105); L=[(mu+mp.sqrt(mu*mu-4))/2 for mu in [-13+s,-13-s]]; X=[(1+l)/(1-l) for l in L]
c3=((15+s)*X[0]+(15-s)*X[1])/17280
print('c3',mp.nstr(c3,30))
for om in [mp.mpf('0.3'),mp.mpf('1.0')]:
    k=2*mp.pi*om
    for N in [80,160,320]:
        Q,inf=parts(3,om,N); h=mp.mpf(1)/N
        r=(Q.real-h**6/30240-c3*h**7)/h**8
        print(om,N,mp.nstr(r,10),' predicted',mp.nstr((21*k**2-1)/1209600,10),flush=True)
