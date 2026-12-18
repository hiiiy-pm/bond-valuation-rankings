"""Post-test exact binary removal, using integer arithmetic at the stored quote midpoint."""
from fractions import Fraction as F
from itertools import product
from price_model import *
from episodes import split
def optimum(items,need):
    # A strict crossing is an integer requirement after clearing all denominators.
    items=sorted(items,reverse=True)
    total=sum(q for v,q in items)
    best=total+1
    if sum(v*q for v,q in items)<need:return None
    # Incumbent obtained by removing all records through the greedy crossing.
    c=0;amount=0
    for v,q in items:
        c+=q*v;amount+=q
        if c>=need:
            best=amount;break
    # Fractional relaxation gives a valid lower bound at every node.
    suff=[0]*(len(items)+1)
    for k in reversed(range(len(items))):
        v,q=items[k];suff[k]=suff[k+1]+v*q
    seen=set()
    def rec(i,left,cost):
        nonlocal best
        if cost>=best:return
        if left<=0:best=cost;return
        if left>suff[i] or (i,left,cost) in seen:return
        seen.add((i,left,cost))
        m=cost;gap=left
        for j in range(i,len(items)):
            v,q=items[j]
            if q*v>=gap:
                m+=(gap+v-1)//v;break
            gap-=v*q;m+=q
        if m>=best:return
        v,q=items[i]
        rec(i+1,left-v*q,cost+q)
        j=i+1
        while j<len(items) and items[j]==items[i]:j+=1
        rec(j,left,cost)
    rec(0,need,0)
    if len(items)<=15:
        alt=min(sum(q for (v,q),on in zip(items,b) if on) for b in product([0,1],repeat=len(items)) if sum(v*q for (v,q),on in zip(items,b) if on)>=need)
        assert alt==best
    # Independent cost-indexed dynamic program. Array arithmetic is scaled
    # by the required pressure for the verification only. The branch solution
    # above uses integer comparisons throughout.
    import math
    unit=math.gcd(*(q for v,q in items))
    size=sum(w//unit for v,w in items)
    table=np.full(size+1,-np.inf)
    table[0]=0.
    end=0
    for rate,amount in items:
        volume=amount//unit
        table[volume:volume+end+1]=np.maximum(table[volume:volume+end+1],table[:end+1]+rate*amount/need)
        end+=volume
    pos=np.flatnonzero(table>=1.)
    assert len(pos) and pos[0]*unit==best
    return best
def solve(p,bank):
    T,Q,K,Z=split(p,bank,True);t,q,k,z=split(p,bank,False)
    r=(q>1000)&np.isin(k,K[Q>1000])
    m=(F(float(p.complex))+F(float(p.market)))/2
    sg=1 if F(float(p.y))>m else -1
    mid=(F(float(p.c))+(m-sg*F(1,10**8))*F(float(p.dv))/1000)*10**8
    a=mid.numerator;b=mid.denominator
    v=[sg*(int(j)*b-a)for j in k]
    need=sum(int(w)*j for w,j in zip(q,v))+1
    assert need>0
    items=[(j,int(w))for j,w,ok in zip(v,q,r)if ok and j>0]
    best=optimum(items,need)
    assert int(best is not None)==p.quote_exposed
    if best is None:return np.nan
    assert best>=p.quote_minimum-1.e-5
    return best
def whole(z,bank):
    out=[]
    for p in z[z.quote_valid==1].itertuples(index=False):
        w=solve(p,bank)
        out.append(dict(u=p.u,m=p.m,all_flip=p.quote_flip,continuous=p.quote_fraction,
                        indivisible=w/(p.volume*p.R),quantity=w))
    return pd.DataFrame(out)

