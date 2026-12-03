import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json, os
d=np.load('results/fanbeam_images.npz'); keys=list(d.keys())
cols={'FFT Ram-Lak':'#257de0','OQF m=1':'#f47230','OQF m=2':'#00b894','OQF m=3':'#f2a600'}
for ph in ['shepp_logan','concentric_circles']:
    ref=d[f'{ph}__ref__']
    fig,ax=plt.subplots(2,5,figsize=(15,6.4),dpi=150)
    noise='20000.0'
    imgs=[('Phantom',ref)]+[(f,d[f'{ph}__{noise}__{f}'.replace(' ','_')]) for f in cols]
    for i,(t,im) in enumerate(imgs):
        ax[0,i].imshow(im,cmap='gray',vmin=0,vmax=1 if ph=='concentric_circles' else 0.5); ax[0,i].set_title(t,fontsize=11); ax[0,i].axis('off')
        if i>0:
            ax[1,i].imshow(np.abs(im-ref),cmap='magma',vmin=0,vmax=0.15); ax[1,i].set_title('|error|',fontsize=10); ax[1,i].axis('off')
    n=ref.shape[0]; r=n//2
    a=ax[1,0]; a.plot(ref[r],color='#444444',lw=2,label='Phantom')
    for f,c in cols.items(): a.plot(d[f'{ph}__{noise}__{f}'.replace(' ','_')][r],color=c,lw=1.2,label=f)
    a.set_title('Central row profile',fontsize=10); a.legend(fontsize=7,frameon=False); a.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Fan-beam FBP, {ph.replace("_"," ")}, Poisson noise I0=2e4 (M=256 detectors, 360 views)',fontsize=12)
    fig.tight_layout(); fig.savefig(f'results/fanbeam_{ph}.png'); plt.close(fig)
print('ok')
