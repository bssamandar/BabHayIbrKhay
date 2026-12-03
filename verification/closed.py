import sys; sys.path.insert(0,'.')
from thm4 import *
def Phi(r,x):
    # sum_{k>=0} k^r x^k as rational function = (x d/dx)^r 1/(1-x)
    if r==0: return 1/(1-x)
    # Eulerian: x A_r(x)/(1-x)^{r+1}
    A={1:lambda x:1,2:lambda x:1+x,3:lambda x:1+4*x+x**2,4:lambda x:1+11*x+11*x**2+x**3,5:lambda x:1+26*x+66*x**2+26*x**3+x**4}[r]
    return x*A(x)/(1-x)**(r+1)
def closed(m,om,N):
    """Coefficients from simplified formulas: K, lambda, C0 (32), CN (33), a,b from 2m-2 equations."""
    h=mp.mpf(1)/N; k=2*mp.pi*om; z=I*k; w=mp.exp(z*h); eh=mp.exp(h); ez=mp.exp(z)
    K=Ksimp(m,om,h)
    if m==1:
        C=[K*w**b for b in range(N+1)]
        D=(1+k**2)*mp.sinh(h)
        C[0]=(mp.cosh(h)+z*mp.sinh(h)-w)/D; C[N]=ez*(mp.cosh(h)-z*mp.sinh(h)-1/w)/D
        return C
    L=[mp.re(x) for x in lams(m,h)[0]]; R=range(m-1); n2=2*(m-1)
    # each unknown vector x=(a_1..a_{m-1}, b_1..b_{m-1}); C0 = c0 + sum(...)
    c0_const=K*w/(w-eh)+1/(1-z); c0_a=[L[q]/(L[q]-eh) for q in R]; c0_b=[L[q]**N/(1-L[q]*eh) for q in R]
    rows=[];rhs=[]
    for n in range(m-1,2*m-2):
        ra=[0]*(m-1); rb=[0]*(m-1); cst=0; rr=0
        for l in range((n+2)//2,m):
            r=2*l-1-n; f=h**r/mp.factorial(r)
            cst+=f*K*Phi(r,1/w); rr+=z**(-(2*l-n))
            for q in R: ra[q]+=f*Phi(r,1/L[q]); rb[q]+=f*L[q]**N*Phi(r,L[q])
        if n%2==1:
            cst-=c0_const
            for q in R: ra[q]-=c0_a[q]; rb[q]-=c0_b[q]
        rows.append(ra+rb); rhs.append(rr-cst)
    # (34)
    rows.append([(L[q]**(N+1)-L[q])/((L[q]-1)*(eh-L[q])) for q in R]+[(L[q]**(N+1)-L[q])/((L[q]-1)*(L[q]*eh-1)) for q in R])
    rhs.append((ez-1)/(z*(z-1)*(1-eh))+K*((ez-w)/((w-1)*(1-eh))+(w-ez*eh)/((w-eh)*(1-eh))))
    # moments alpha=1..m-2 : sum_b C_b (h b)^al = g_al ; interior sums done numerically-exact (finite sums)
    g,ge=moments(m,om)
    for al in range(1,m-1):
        ra=[sum(L[q]**b*(h*b)**al for b in range(1,N)) for q in R]; rb=[sum(L[q]**(N-b)*(h*b)**al for b in range(1,N)) for q in R]
        cst=sum(K*w**b*(h*b)**al for b in range(1,N))
        # C_N from (33) contributes 1^al * CN
        cN=K*(eh*(ez-w)+w*(1-ez))/((w-1)*(w-eh))+((z-1)*ez+1)/(z*(z-1))
        cNa=[(L[q]**N*(eh-L[q])+L[q]*(1-eh))/((1-L[q])*(eh-L[q])) for q in R]
        cNb=[(L[q]**(N+1)*(eh-1)+L[q]*(1-L[q]*eh))/((1-L[q])*(L[q]*eh-1)) for q in R]
        rows.append([ra[q]+cNa[q] for q in R]+[rb[q]+cNb[q] for q in R]); rhs.append(g[al]-cst-cN)
    x=mp.lu_solve(mp.matrix(rows),mp.matrix(rhs)); a=[x[q] for q in R]; b=[x[m-1+q] for q in R]
    C=[K*w**be+sum(a[q]*L[q]**be+b[q]*L[q]**(N-be) for q in R) for be in range(N+1)]
    C[0]=c0_const+sum(a[q]*c0_a[q]+b[q]*c0_b[q] for q in R)
    C[N]=K*(eh*(ez-w)+w*(1-ez))/((w-1)*(w-eh))+((z-1)*ez+1)/(z*(z-1))+sum(a[q]*(L[q]**N*(eh-L[q])+L[q]*(1-eh))/((1-L[q])*(eh-L[q]))+b[q]*(L[q]**(N+1)*(eh-1)+L[q]*(1-L[q]*eh))/((1-L[q])*(L[q]*eh-1)) for q in R)
    return C,dict(K=K,L=L,a=a,b=b)
if __name__=='__main__':
    for m in [1,2,3,4]:
        for om in [0.3,2.2,7.9]:
            for N in [8,20]:
                Cg=solve(m,om,N)[0]; Cc=closed(m,om,N); Cc=Cc[0] if isinstance(Cc,tuple) else Cc
                print(m,om,N,'max|closed-gt|=',mp.nstr(max(abs(x-y) for x,y in zip(Cc,Cg)),3),' max|C|',mp.nstr(max(abs(x) for x in Cg),3))
