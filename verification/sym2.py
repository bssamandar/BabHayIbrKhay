import sympy as sp
l,E,w,z,K,LN,ez=sp.symbols('lambda E w z K Lambda_N e_z')
a,b=sp.symbols('a b')
# Eq A (n=1 equation combined with (32))
A1=l*(1-E)/((l-1)*(l-E)); B1=LN*l*(1-E)/((1-l)*(1-l*E))
R1=1/(z*(1-z))+K*w*(E-1)/((w-E)*(w-1))
# Eq B (34)
A2=(LN*l-l)/((l-1)*(E-l)); B2=(LN*l-l)/((l-1)*(l*E-1))
R2=(ez-1)/(z*(z-1)*(1-E))+K*((ez-w)/((w-1)*(1-E))+(w-ez*E)/((w-E)*(1-E)))
sol=sp.solve([A1*a+B1*b-R1,A2*a+B2*b-R2],[a,b],dict=True)[0]
for v in (a,b):
    print(v,'=',sp.factor(sp.simplify(sol[v])))
