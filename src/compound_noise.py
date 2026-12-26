"""S307. Exact effect of correlation across rows on exterior coefficients.

Write W_j(Z) for the vector of all j by j minors of Z. Then
 e_j(X'Y/n) = <W_j(X),W_j(Y)>/n^j.
If panels X,Y are independent with mean M, its expectation depends on
their two expected compound vectors. At j=2 these are W_2(M)+B_X,
W_2(M)+B_Y, where B_X is the expected minor vector of the X errors.
The entries are Cov(E_ia,E_jb)-Cov(E_ib,E_ja). Consequently arbitrary
row dependence is harmless for e2 if every cross-feature covariance
block of the errors is symmetric. Lagged directional correlations can
break the condition. At zero signal, common disturbance laws produce a
nonnegative excess ||B||^2/n^2 if views are independent.

For centered Gaussian errors with that symmetry every expected noise
minor of positive order vanishes. In each Wick pairing, interchange
the two column indices assigned to a single paired set of rows. Signs
switch and the product of covariance factors is unchanged. Odd centered
moments are zero. Expanding by minors of E and M proves the statement
for every order. More generally zero expected minors suffice without a
Gaussian assumption. Any common deterministic row and column maps
preserve this property by Cauchy-Binet. Rank-one perturbations have it
if entries are centered. Fully correlated arbitrary whole-panel errors
are different: any homogeneous degree-d polynomial in eigenvalues needs
2d independent runs with unrestricted errors within each run, by
Bernoulli variation of the entire panel along a scaling ray. 2d suffice
by ordinary multilinear polarization. This includes e_d when nonzero.

At order two let X_1...X_4 iid with common M. Write W=W_2(M), B
as above. In units n^-2,
 area2 = ||W+B||^2; area4=||W||^2 in expectation,
 contrast = e2(cross((X1-X2)/sqrt(2),(X3-X4)/sqrt(2)))
 has expectation ||B||^2/n^2. Thus area2-area4-contrast targets
 2<W,B>/n^2. All these estimators can have negative observations.
"""
from itertools import combinations
import numpy as np
from response_area import area

def wedge(x):
    i,j=np.triu_indices(x.shape[-2],1);a,b=np.triu_indices(x.shape[-1],1)
    return (x[...,i[:,None],a]*x[...,j[:,None],b]-x[...,i[:,None],b]*x[...,j[:,None],a]).reshape(*x.shape[:-2],-1)

def excess(x):
    a=[]
    pairs=list(combinations(range(4),2))
    for (i,j),(u,v)in zip(pairs[:3],pairs[::-1]):
        a.append(area(x[...,i,:,:]-x[...,j,:,:],x[...,u,:,:]-x[...,v,:,:])/4)
    return np.mean(a,axis=0)
