import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
r=json.load(open('results/oqf_freq_response.json'))
fig,a=plt.subplots(figsize=(6,3.6),dpi=200)
x=np.linspace(0,1,400)
a.plot(x,np.ones_like(x),color='#257de0',lw=2,label='Ram-Lak (ideal ramp)')
a.plot(x,np.sinc(x/2),color='#888888',lw=1.5,ls='--',label='Shepp-Logan window')
a.plot(x,np.cos(np.pi*x/2),color='#888888',lw=1.5,ls=':',label='cosine window')
for k,c in [('OQF m=2','#00b894'),('OQF m=3','#f2a600')]:
    f=np.array(r[k]['f']);H=np.array(r[k]['H']);s=f>0.01; a.plot(f[s],H[s]/f[s],color=c,lw=2,label=k)
a.set_xlabel(r'$\omega/\Omega$ ($\Omega$ = Nyquist frequency)'); a.set_ylabel(r'$H(\omega)/|\omega|$')
a.set_ylim(0,1.08); a.set_xlim(0,1); a.legend(fontsize=8,frameon=False,loc='lower left')
a.spines[['top','right']].set_visible(False); a.grid(alpha=.25)
fig.tight_layout(); fig.savefig('results/oqf_freq_response.png'); plt.close(fig)
d=np.load('results/conebeam_slices.npz'); ref=d['ref']
fig,ax=plt.subplots(2,4,figsize=(11,5.6),dpi=170)
names=[('Phantom',ref),('FFT Ram-Lak',d['I0=2e+04__FFT_Ram-Lak']),('OQF m=2',d['I0=2e+04__OQF_m=2']),('OQF m=3',d['I0=2e+04__OQF_m=3'])]
for j,zi in enumerate([0,1]):
    for i,(t,v) in enumerate(names):
        ax[j,i].imshow(v[zi],cmap='gray',vmin=0,vmax=0.5); ax[j,i].axis('off')
        ax[j,i].set_title(f'{t}, '+('z=0' if zi==0 else 'z=0.25'),fontsize=10)
fig.suptitle('Cone-beam FDK, 3D Shepp-Logan, Poisson noise I0=2e4 (192x192 detector, 240 views)',fontsize=11)
fig.tight_layout(); fig.savefig('results/conebeam_slices.png'); plt.close(fig); print('ok')
