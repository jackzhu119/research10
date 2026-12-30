"""Independent high-precision check of the scalar S710 contribution."""
import mpmath as mp
from high_precision import dec,decode,tr,transpose_sum,matrix,fro,spacing,logchange,vector


def mag(a):
    return a.apply(abs)


def recompute(raw,x,head,p):
    d=x.shape[0];a=[dec(t)for t in raw]
    h,w,_=decode(a,d,head)
    r,rw,rb=decode([spacing(t,p)for t in a],d,head)
    v=transpose_sum(matrix(x));v/=tr(v)
    if head=='tangent':v=(9*v+mp.eye(d)/d)/10
    m=h*v*h.T
    if head=='csp':
        terms=[];t=[];c=[];logerror=[]
        f=[mp.log(m[i,i]/tr(m))for i in range(4)]
        s=mp.fsum(w)
        p2=r*mag(v)*r.T
        for i in range(4):
            for j in range(d):
                terms.append(2*r[i,j]*abs((w[i]/m[i,i]-s/tr(m))*(h*v)[i,j]))
        first=[2*mp.fdot(mag((h*v)[i,:]),r[i,:])for i in range(4)]
        for i in range(5):
            b=first[i]if i<4 else mp.fsum(first)
            g=p2[i,i]if i<4 else tr(p2)
            denom=m[i,i]if i<4 else tr(m)
            rho=(b+g)/denom
            if rho>=1:return mp.inf
            t.append(g/denom)
            c.append(rho**2/(2*(1-rho)))
            logerror.append(-mp.log1p(-rho))
        linear=mp.fsum(terms)
        pair=mp.fsum(rw[i]*(logerror[i]+logerror[-1])for i in range(4))
        coeff=w+[-s]
        worst=max(mp.fsum(max(a*(-b),a*l)for a,b,l in zip(coeff,c,t)),
                  mp.fsum(max(a*b,-a*l)for a,b,l in zip(coeff,c,t)))
    else:
        eig,q=mp.eigsy(m)
        f=vector(q*mp.diag([mp.log(e)for e in eig])*q.T)
        u=fro(r)*mp.sqrt(max(mp.eigsy(v,eigvals_only=True))/min(eig))
        if u>=1:return mp.inf
        pair=fro(rw)*logchange(u)
        coeff=mp.matrix(d);a=0
        for i in range(d):
            for j in range(i,d):
                coeff[i,j]=coeff[j,i]=w[a]/(1 if i==j else mp.sqrt(2))
                a+=1
        gain=mp.matrix(d)
        for i in range(d):
            for j in range(d):
                g,k=eig[i],eig[j]
                gain[i,j]=1/g if g==k else mp.log1p((g-k)/k)/(g-k)
        terms=[]
        for i in range(d):
            for j in range(i,d):
                # Push a basis perturbation through the forward derivative.
                e=mp.matrix(d);e[i,j]=e[j,i]=1
                a=q.T*(h*v*e.T+e*v*h.T)*q
                a=q*mp.matrix([[a[k,l]*gain[k,l]for l in range(d)]for k in range(d)])*q.T
                terms.append(r[i,j]*abs(mp.fdot(w,vector(a))))
        linear=mp.fsum(terms)
        d2=tr(mag(m**-1)*r*mag(v)*r.T)
        rho=2*mp.sqrt(d2)+d2
        if rho>=1:return mp.inf
        c=rho**2/(1-rho)
        vals=mp.eigsy(coeff,eigvals_only=True)
        worst=max(mp.fsum(max(-z*c,z*d2)for z in vals),mp.fsum(max(z*c,-z*d2)for z in vals))
    return rb+mp.fsum(z*abs(y)for z,y in zip(rw,f))+pair+linear+worst
