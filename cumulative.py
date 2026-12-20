"""Exact threshold examples for Theorem 4. Rational sines and cosines only."""
from fractions import Fraction as Q
from geometry import width
from math import isqrt
import numpy as np

def rational(x):
    if isinstance(x,float):raise TypeError('Use an integer, fraction or exact string')
    return Q(x)

def root(x):
    z=Q(isqrt(x.numerator),isqrt(x.denominator))
    if z*z!=x:raise ValueError('irrational intermediate; supply rational circle points')
    return z

def budget(cosines,old_dimension,ambient,kappa=1,delta=0):
    """Return cost and feasibility. Cosines include zeros to length dim V.
    Input is assumed to describe a compatible pair, including any intersections.
    """
    cs=list(map(rational,cosines))
    k=rational(kappa)
    d=rational(delta)
    assert k>=1 and 0<=d<1 and all(0<=c<=1 for c in cs)
    if not (0<=old_dimension<=ambient and len(cs)<=ambient
            and sum(c>0 for c in cs)<=old_dimension):
        raise ValueError('dimension mismatch')
    if len(cs)+old_dimension>ambient:return float('inf'),False
    cost=0
    for c in cs:
        if d and c<=d:c=Q(0)
        elif d:c=c*root(1-d*d)-d*root(1-c*c)
        k2=k*k
        r=max(Q(0),((k2+1)*c-(k2-1))/((k2+1)-(k2-1)*c))
        cost+=width(1-r*r)
    return cost,cost<=ambient

def simulate(n):
    # Two long runs. The first moments carry information across the switch.
    a=np.array([1.,.2])
    b=np.array([1.,-.3])
    m=v=0.
    total=np.zeros(2)
    for j in range(1,n+1):
        x=a if 4*j<=n else b
        m=.9*m+.1*x
        v=.999*v+.001*x*x
        total+=m/(1-.9**j)/np.sqrt(v/(1-.999**j))
    return total/n
if __name__=='__main__':
    assert budget(['4/5'],1,2)==(3,False)
    assert budget(['4/5'],1,2,2)==(2,True)
    assert budget(['4/5'],1,2,3)==(1,True)
    assert budget([1],1,2,1,'3/5')==(3,False)
    assert budget([1],1,2,1,'4/5')==(2,True)
    assert budget([0,0],0,2)==(2,True)
    assert budget(['4/5','3/5'],2,5)==(5,True)
    print('seven exact comparisons passed')
    for n in [100,1000,10000,100000]:
        print('two runs',n,simulate(n),'target [1, -0.5]')
    assert np.linalg.norm(simulate(100000)-[1,-.5])<.01
