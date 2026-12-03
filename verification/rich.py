import sys; sys.path.insert(0,'.')
from closed import *
mp.mp.dps=40
B={2:mp.mpf(1)/720,3:mp.mpf(1)/30240}
for m in [2,3]:
  for om in [0.5,3.0]:
    r={}
    for N in [16,32,64]:
      C=closed(m,om,N)[0]; r[N]=mp.re(norm2(m,om,C))*N**(2*m)
    ext=2*r[64]-r[32]; ext2=(4*(2*r[64]-r[32])-(2*r[32]-r[16]))/3
    print(m,om,'ratios',[mp.nstr(r[n],8) for n in r],'Richardson',mp.nstr(ext,6),mp.nstr(ext2,6),'ref',mp.nstr(B[m],6),flush=True)
