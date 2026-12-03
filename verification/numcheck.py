import mpmath as mp; mp.mp.dps=50; I=mp.mpc(0,1)
def D0(i,j): return sum((-1)**(i-l)*mp.binomial(i,l)*(mp.mpf(l)**j) for l in range(i+1))
for (hv,om) in [(mp.mpf('0.3'),mp.mpf('0.41')),(mp.mpf(1)/9,mp.mpf('2.6')),(mp.mpf(1)/40,mp.mpf('11.3'))]:
    k=2*mp.pi*om; w=mp.exp(I*k*hv); E=mp.exp(hv); co=mp.cos(k*hv)
    for m in [2,3]:
        den30=E/(E-w)-1/(1-w*E)+2*w/(w-1)*sum(hv**(2*l-1)/mp.factorial(2*l-1)*sum(D0(al,2*l-1)/(w-1)**al for al in range(2*l)) for l in range(1,m))
        Dm=mp.sinh(hv)/(mp.cosh(hv)-co)-hv/(1-co)+(hv**3*(2+co)/(6*(1-co)**2) if m==3 else 0)
        print('m',m,'h',mp.nstr(hv,3),'om',om,' |den30-Delta|=',mp.nstr(abs(den30-Dm),3))
# lambda formulas
for hv in [mp.mpf('0.1'),mp.mpf('0.5'),mp.mpf(1)/64]:
    s,c=mp.sinh(hv),mp.cosh(hv)
    mu2=2*(hv*c-s)/(hv-s); l2=(mu2+mp.sqrt(mu2**2-4))/2
    P2=lambda L:(1-mp.exp(2*hv))*(1-L)**2-2*hv*(L*(mp.exp(2*hv)+1)-mp.exp(hv)*(L**2+1))
    A=hv**3+6*hv-6*s; B=-2*(hv**3+6*hv)*c+24*s+4*hv**3-12*hv; Cc=8*((3*hv-hv**3)*c-3*s)
    P4=lambda L:(1-mp.exp(2*hv))*(1-L)**4-2*(L*(mp.exp(2*hv)+1)-mp.exp(hv)*(L**2+1))*(hv*(1-L)**2+hv**3*(1+4*L+L**2)/6)
    r=[]
    for sg in [1,-1]:
        mu=(-B+sg*mp.sqrt(B**2-4*A*Cc))/(2*A); lk=(mu+mp.sqrt(mu**2-4))/2; r.append((mp.nstr(lk,12),mp.nstr(abs(P4(lk)),3)))
    print('h',mp.nstr(hv,4),'m=2 lam',mp.nstr(l2,12),'|P2|',mp.nstr(abs(P2(l2)),3),' m=3',r)
