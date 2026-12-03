import sys; sys.path.insert(0,'.')
from closed import *
mp.mp.dps=40
print('== m=2 explicit a1,b1 and C0/CN forms ==')
for om in [0.3,2.2,7.9]:
  for N in [6,25]:
    h=mp.mpf(1)/N; k=2*mp.pi*om; z=I*k; w=mp.exp(z*h); E=mp.exp(h); ez=mp.exp(z)
    C,info=closed(2,om,N); Cg=solve(2,om,N)[0]
    K=info['K']; l=info['L'][0]; LN=l**N
    Th=K*w/((w-1)*(w-E))-1/(z*(z-1)*(E-1))
    a1=(l-1)*(E-l)*(1-LN*ez)/(l*(1-LN**2))*Th
    b1=(l-1)*(l*E-1)*(LN-ez)/(l*(1-LN**2))*Th
    C0=K*w/(w-1)-1/z+a1*l/(l-1)+b1*LN/(1-l)
    Cb=[K*w**b+a1*l**b+b1*l**(N-b) for b in range(N+1)]
    CN=K*(E*(ez-w)+w*(1-ez))/((w-1)*(w-E))+((z-1)*ez+1)/(z*(z-1))+a1*(LN*(E-l)+l*(1-E))/((1-l)*(E-l))+b1*(LN*l*(E-1)+l*(1-l*E))/((1-l)*(l*E-1))
    Cb[0]=C0; Cb[N]=CN
    print(om,N,'|a1-a1num|',mp.nstr(abs(a1-info['a'][0]),3),'|b1-..|',mp.nstr(abs(b1-info['b'][0]),3),' max|C-gt|',mp.nstr(max(abs(x-y) for x,y in zip(Cb,Cg)),3))
print('== exactness ==')
for m in [1,2,3]:
  for om in [0.3,2.2]:
    N=12; h=mp.mpf(1)/N; k=2*mp.pi*om
    C=closed(m,om,N); C=C[0] if isinstance(C,tuple) else C
    tests=[('x^%d'%a,(lambda a: lambda x: x**a)(a)) for a in range(m-1)]+[('e^-x',lambda x: mp.exp(-x)),('e^x',lambda x: mp.exp(x)),('x^%d'%(m-1),lambda x: x**(m-1))]
    out=[]
    for nm,f in tests:
        ex=mp.quad(lambda x: mp.exp(I*k*x)*f(x),[0,1]); ap=sum(C[b]*f(h*b) for b in range(N+1))
        out.append('%s:%s'%(nm,mp.nstr(abs(ex-ap),2)))
    print('m',m,'om',om,' '.join(out))
