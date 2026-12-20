"""Numerical helpers, not interval certificates. Columns of U and V must be orthonormal."""
from fractions import Fraction
from math import sqrt, atan, acos, cos, pi, floor
import numpy as np


def width(q):
    """q is the SQUARED sine, given exactly as an integer, string or Fraction."""
    if isinstance(q,float):
        raise TypeError("Use a rational input to decide critical cases")
    q=Fraction(q)
    if not 0<=q<=1:raise ValueError(q)
    if q==0:return float("inf")
    return 1 if q==1 else floor(1/q)+1


def principal(U,V):
    if U.ndim!=2 or V.ndim!=2 or len(U)!=len(V) or not V.shape[1]:
        raise ValueError("Need a common ambient space and nonempty V")
    for B in U,V:
        if not np.isrealobj(B) or not np.allclose(B.T@B,np.eye(B.shape[1]),atol=2e-10,rtol=0):
            raise ValueError("Use real orthonormal columns")
    P,s,Q=np.linalg.svd(U.T@V,full_matrices=True)
    return U@P,V@Q.T,np.pad(np.clip(s,0.,1.),(0,V.shape[1]-len(s)))


def finish(B):
    return np.linalg.qr(B,mode="complete")[0][:,B.shape[1]:]


def ideal(U,V):
    """Construct a rotation in the interior of nontrivial angle cells.
    Near zero, right angles or an integer boundary supply analytic directions separately.
    """
    u,v,c=principal(U,V)
    d,r=v.shape
    if np.any(c[:min(r,u.shape[1])]<1e-8) or np.any(c>1-1e-10):
        raise ValueError("endpoint or near-degenerate pair")
    source=[]
    target=[]
    start=0
    for i,z in enumerate(c):
        if i>=u.shape[1]:
            if start>=d:raise ValueError("too few coordinates")
            source.append(v[:,i])
            target.append(np.eye(d)[:,start])
            start+=1
            continue
        s=np.sqrt(1-z*z)
        q=1/(s*s)
        if abs(q-round(q))<1e-8*q:raise ValueError("ambiguous width")
        m=1+floor(q)
        if start+m>d:raise ValueError("too few coordinates")
        source.extend([(v[:,i]-z*u[:,i])/s,u[:,i]])
        flat=np.zeros(d)
        flat[start:start+m]=1/sqrt(m)
        tilted=-flat/sqrt(m-1)
        tilted[start]=sqrt((m-1)/m)
        target.extend([flat,tilted])
        start+=m
    X,Y=map(np.column_stack,(source,target))
    R=Y@X.T+finish(Y)@finish(X).T
    if not np.allclose(R.T@R,np.eye(d),atol=1e-9,rtol=0):raise ArithmeticError("ill conditioned")
    return R,start


def frontier(U,V,kappa,gamma=1.):
    """Positive epsilon, arbitrarily small gradients. Return optimal relative leakage and R."""
    K=kappa*kappa
    if kappa<1 or not 1<=gamma<=K or not np.isfinite(K):raise ValueError("gain range")
    u,v,c=principal(U,V)
    d,r=v.shape
    p=max(gamma,2*K/(K+1))
    if r+U.shape[1]>d:return 1.,np.eye(d)*sqrt(p)
    zmax=sqrt(max(0.,(p-1)*(K-p)))
    angle=min(pi/2,acos(c[0])+atan(zmax/p))
    # Disjoint two-dimensional planes, with auxiliary directions for exact intersections.
    M=p*np.eye(d)
    union=np.column_stack((u,v))
    left,sv,_=np.linalg.svd(union,full_matrices=True)
    extras=iter(left[:,int(np.sum(sv>1e-10)):].T)
    for i in range(min(r,u.shape[1])):
        x=v[:,i]
        if np.linalg.norm(u[:,i]-x)<1e-10:
            h=next(extras)
            z=zmax
        else:
            h=c[i]*x-u[:,i]
            s=np.linalg.norm(h)
            if s<1e-7:raise ArithmeticError("near intersection")
            h=h/s
            z=min(zmax,p*c[i]/s)
        M+=(K+1-2*p)*np.outer(h,h)+z*(np.outer(x,h)+np.outer(h,x))
    R0=np.linalg.cholesky(M).T
    Q=np.linalg.qr(R0@v,mode='complete')[0]
    R=Q.T@R0
    if not np.allclose(R.T@R,M,atol=1e-9,rtol=1e-9):raise ArithmeticError("factorization")
    return cos(angle) if angle<pi/2 else 0.,R


if __name__=='__main__':
    print('widths', [width(q) for q in ['0','1/2','501/1000','1']])
    U=np.array([[.8],[.6]])
    V=np.array([[1.],[0.]])
    for g in (1.,2.,3.,4.):
        leak,R=frontier(U,V,2.,g)
        print('gamma',g,'leakage',round(leak,7),'condition',round(np.linalg.cond(R),7))
