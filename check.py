"""Independent numerical and exact checks. Only NumPy and the standard library."""
from fractions import Fraction as F
from itertools import product
import numpy as np
from geometry import frontier, ideal, width
rng=np.random.default_rng(206)
close=np.testing.assert_allclose

def adam(seq,eps):
    m=v=np.zeros_like(seq[0])
    for i,g in enumerate(seq,1):
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        den=np.sqrt(v/(1-.999**i))+eps
        yield np.divide(m/(1-.9**i),den,out=np.zeros_like(g),where=den>0)

def norm(A):return np.linalg.norm(A,2)
def unit(n):return np.linalg.qr(rng.normal(size=(n,n)))[0]

def hand():
    assert [width(q)for q in ['0','1/2','1','501/1000','1/3']]==[float("inf"),3,1,2,4]
    for m in range(2,300):
        assert width(F(1,m))==m+1 and width(F(1,m)+F(1,10**18))==m
    # Congruent first sign, unequal damping at any positive epsilon.
    for e in [F(0),F(1,10**8),F(1),F(100)]:
        a,b=F(4,5),F(3,5)
        assert 5*(a/(a+e)-b/(b+e))==e/((a+e)*(b+e))
    # Positive epsilon single-radius example. The new gradient is (1,2).
    # With e=1, (4,-3) kills (1/2,2/3) but neither g nor the response at t=2.
    assert 4*F(1,2)-3*F(2,3)==0 and 4*F(2,3)-3*F(4,5)!=0
    # No equal-denominator cancellation after arbitrary warm start.
    assert 5*F(1,2)-5*F(1,3)!=0
    # Saturation appears at discontinuities: an arbitrarily small contaminating coordinate.
    for b in [1e-4,1e-12]:
        assert np.sign(np.array([1,b]))[1]==1
    # Exact rank of an integer-direction sign table, including zero rows and negatives.
    count=0
    vectors=[(0,0),(1,0),(-2,0),(0,1),(1,1),(1,-1),(-2,-2)]
    for rows in product(vectors,repeat=4):
        reps=set((F(i,j) if j else None)for i,j in rows if i or j)
        signs=[[np.sign(x*i+y*j) for i,j in rows]for x,y in product(range(-2,3),repeat=2)]
        assert np.linalg.matrix_rank(signs)==len(reps)
        count+=1
    print('directions checked',count)

def block():
    d=12
    Q=unit(d)
    U=Q[:,:3]
    c=np.sqrt([.76,.57,.32])
    V=U*c+Q[:,3:6]*np.sqrt(1-c*c)
    R,n=ideal(U,V)
    assert n==5+3+2
    close(R.T@R,np.eye(d),atol=1e-12)
    # Evaluate a canonical block matrix with structural zeros, never threshold real training gradients.
    g=R@V
    H=np.array([g@z for z in rng.normal(size=(20,3))])
    H[:,n:]=0
    worst=max(norm(U.T@R.T@y) for y in adam(H,0.))
    assert worst<1e-10
    # Show the vulnerability of a nominal zero to floating arithmetic.
    worst_fp=max(norm(U.T@R.T@y) for y in adam([g@z for z in np.eye(3)],0.))
    print('ideal budget, structured and unmasked float residuals',n,worst,worst_fp)

def positive():
    count=0
    for d,u,r in [(7,4,2),(7,2,4),(5,1,1),(4,3,2),(5,0,3),(6,3,3)]:
        for intersect in [False,True]:
            U=unit(d)[:,:u]
            V=unit(d)[:,:r]
            if intersect and u:
                V=np.linalg.qr(np.column_stack((U[:,0],V[:,1:])))[0]
            for k in [1.,1.1,2.,5.]:
                for g in [1.,(k*k+1)/2,k*k]:
                    target,R=frontier(U,V,k,g)
                    eig=np.linalg.eigvalsh(R.T@R)
                    assert eig.min()>=1-1e-9 and eig.max()<=k*k+1e-9
                    assert min(np.linalg.eigvalsh(V.T@R.T@R@V))>=g-1e-9
                    Y=np.linalg.qr(R.T@R@V)[0]
                    if u:close(norm(U.T@Y),target,atol=1e-8)
                    for e in [1e-5,1.,100.]:
                        gs=[V@t for t in rng.normal(size=(12,r))]
                        for i,y in enumerate(adam([R@a for a in gs],e)):
                            v=R.T@y
                            assert norm(U.T@v)<=target*norm(v)+1e-7
                            if not i:
                                t=norm(gs[i])
                                assert v@gs[i]>=g*t*t/(e+np.sqrt(g)*t)-1e-9
                    count+=1
    print('frontier cases',count)

def equivalent():
    # Independent forward and backward calculations on a trainable product.
    # New and old parameterizations compared with transported epsilon and rate.
    A,B,X,Y=[rng.normal(size=s)for s in [(5,7),(3,5),(7,8),(3,8)]]
    def run(R,eps,eta,sgd=False):
        a,b=R@A,B@np.linalg.inv(R)
        m=[0.,0.]
        v=[0.,0.]
        for i in range(1,26):
            D=b@a@X-Y
            grad=[b.T@D@X.T,D@X.T@a.T]
            for j,w in enumerate([a,b]):
                h=grad[j]
                m[j]=.9*m[j]+.1*h
                v[j]=.999*v[j]+.001*h**2
                w-=eta[j]*(h if sgd else m[j]/(1-.9**i)/(np.sqrt(v[j]/(1-.999**i))+eps[j]))
            yield b@a
    Q=unit(5)
    D=np.array([.1,.2,.9,3.,10.])
    lr=1e-3
    e=.05
    for p,q in zip(run(Q,[e]*2,[lr]*2,True),run(np.eye(5),[e]*2,[lr]*2,True)):close(p,q,atol=1e-12)
    s=[D[:,None],1/D[None,:]]
    base=list(run(D[:,None]*Q,[e]*2,[lr]*2))
    paired=list(run(Q,[e*a for a in s],[lr/a for a in s]))
    mismatch=list(run(Q,[e]*2,[lr/a for a in s]))
    close(base,paired,atol=1e-11,rtol=0.)
    assert norm(base[-1]-mismatch[-1])>1.e-6
    print('25-step errors, full transport vs rate alone',norm(base[-1]-paired[-1]),norm(base[-1]-mismatch[-1]))

if __name__=='__main__':
    hand()
    block()
    positive()
    equivalent()

