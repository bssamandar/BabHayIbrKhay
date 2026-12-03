import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=json.load(open('compare_results.json')); r=d['err']; Ns=d['Ns']
sty={'Trapezoid':('#9aa0a6','-',':'),'Simpson':('#5f6368','-',':'),
     'Filon-trap.':('#8ab4f8','--','s'),'Filon-Simpson':('#257de0','--','s'),'Filon-spline':('#0b3d91','--','s'),
     'OQF m=1':('#f2a600','-','o'),'OQF m=2':('#f47230','-','o'),'OQF m=3':('#00b894','-','o')}
labs={'f1':r'$\cos 3x+xe^{x/2}$','f2':r'$1/(1+25x^2)$','f3':r'$|x-0.4|^{5/2}$','f4':r'$\sqrt{(0.16-(x-0.5)^2)_+}$'}
fig,ax=plt.subplots(2,4,figsize=(15,7.2),dpi=150)
for j,om in enumerate(['10.3','50.7']):
  for i,f in enumerate(['f1','f2','f3','f4']):
    a=ax[j,i]
    for m,(c,ls,mk) in sty.items():
        a.loglog(Ns,[r[f][om][m][str(n)] for n in Ns],color=c,ls=ls,marker=None if mk==':' else mk,ms=4,lw=1.6,label=m)
    a.set_title(f'{labs[f]},  $\\omega$={om}',fontsize=10); a.set_xticks(Ns); a.set_xticklabels(Ns); a.minorticks_off()
    a.grid(alpha=.25); a.spines[['top','right']].set_visible(False)
    if i==0: a.set_ylabel('absolute error')
    if j==1: a.set_xlabel('N')
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=8,frameon=False,fontsize=9)
fig.tight_layout(rect=(0,0.05,1,1)); fig.savefig('compare_errors.png'); print('ok')
