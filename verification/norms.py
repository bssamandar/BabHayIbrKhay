import sys; sys.path.insert(0,'.')
from closed import *
mp.mp.dps=40
B={1:mp.mpf(1)/12,2:mp.mpf(1)/720,3:mp.mpf(1)/30240}
phi=lambda x: mp.cos(3*x)+x*mp.exp(x/2)   # test function
for m in [1,2,3]:
  dphi=lambda x,n: mp.diff(phi,x,n)
  nphi=mp.sqrt(mp.quad(lambda x: abs(dphi(x,m)+dphi(x,m-1))**2,[0,1]))
  for om in [0.5,3.0]:
    prev=None
    for N in [8,16,32]:
      h=mp.mpf(1)/N; k=2*mp.pi*om
      C=closed(m,om,N); C=C[0] if isinstance(C,tuple) else C
      n2=mp.re(norm2(m,om,C)); n=mp.sqrt(n2)
      ex=mp.quad(lambda x: mp.exp(I*k*x)*phi(x),[0,1]); err=abs(ex-sum(C[b]*phi(h*b) for b in range(N+1)))
      order='' if prev is None else mp.nstr(mp.log(prev/n)/mp.log(2),4)
      print('m=%d om=%s N=%d ||l||=%s  ||l||^2/h^%d=%s (ref %s)  order=%s  |err|=%s  bound=%s' % (m,om,N,mp.nstr(n,6),2*m,mp.nstr(n2/h**(2*m),8),mp.nstr(B[m],8),order,mp.nstr(err,4),mp.nstr(n*nphi,4)),flush=True)
      prev=n
