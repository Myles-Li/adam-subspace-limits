"""Small numerical diagnostics. No downloaded optimizer code is executed."""
import torch as t
t.set_num_threads(1)
t.set_default_dtype(t.float64)
t.manual_seed(1201)

def polar(g,dtype):
    x=g.to(dtype)
    if g.size(0)>g.size(1):x=x.T
    x=x/(x.norm()+1e-7)
    for _ in range(5):
        gram=x@x.T
        x=3.4445*x+(-4.775*gram+2.0315*gram@gram)@x
    return (x.T if g.size(0)>g.size(1) else x).double()

def sample(shape):
    g=t.randn(shape)
    u,v=[t.linalg.qr(t.randn(d,d)).Q for d in shape]
    def residual(f):
        x=f(g)
        return float((u.T@f(u@g@v.T)@v-x).norm()/x.norm())
    exact=[residual(lambda g:polar(g,d)) for d in (t.float64,t.float32,t.bfloat16)]
    # Splitting the rotated row dimension changes the operation.
    split=residual(lambda g:t.cat([polar(m,t.float64) for m in g.chunk(2)]))
    print(shape,'relative update residual (fp64,fp32,bf16), row split',exact,split)
    assert exact[0]<1e-10 and split>.01 and exact[2]>1e-4

def pair():
    a,b=t.randn(9,12),t.randn(5,9)
    ma,mb=t.randn_like(a),t.randn_like(b)
    target=t.randn(5,12)
    q=t.linalg.qr(t.randn(9,9)).Q
    def trajectory(rot,mode):
        A,B=rot@a,b@rot.T
        P,R=(ma,mb) if mode=='stale' else (rot@ma,mb@rot.T)
        history=[]
        m,v=0,0
        for i in range(1,13):
            # Independently differentiate the product loss in each frame.
            A.requires_grad_()
            B.requires_grad_()
            ga,gb=t.autograd.grad(((B@A-target)**2).mean(),(A,B))
            A,B=A.detach(),B.detach()
            P,R=.95*P+.05*ga,.95*R+.05*gb
            da=polar(.95*P+.05*ga,t.float64)
            db=polar(.95*R+.05*gb,t.float64)
            if mode=='hybrid':
                m=.9*m+.1*gb
                v=.999*v+.001*gb.square()
                db=(m/(1-.9**i))/((v/(1-.999**i)).sqrt()+1e-8)
            A=.999*A-.02*da
            B=.999*B-.02*db
            history.append(B@A)
        return t.stack(history)
    for mode in ['aligned','stale','hybrid']:
        err=float((trajectory(t.eye(9),mode)-trajectory(q,mode)).abs().max())
        print('12-step max product deviation',mode,err)
        assert err<1e-10 if mode=='aligned' else err>1e-4
if __name__=='__main__':
    for shape in ((8,16),(16,8),(8,8)):sample(shape)
    pair()
