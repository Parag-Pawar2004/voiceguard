import numpy as np
def eer(b,s):
    a=np.r_[b,s]; y=np.r_[np.ones(len(b)),np.zeros(len(s))][np.argsort(a,kind='mergesort')]; fr=np.r_[0,np.cumsum(y)/len(b)]; fa=np.r_[1,1-np.cumsum(1-y)/len(s)]; i=np.argmin(abs(fr-fa)); return 50*(fr[i]+fa[i])
