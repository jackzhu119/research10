"""S284. Observation-wise evidence for permutation groups, including ties.

Precedents: Koning 2310.01153v5 Sec. 5.3 (orbit-wise Doob bounds), examples
8, 13 and Lemma 4; Koning and van Meer 2501.03982v5 on inducing sequential
tests; Saha and Ramdas 2310.14293v2 on pairwise betting. We use full observation
filtrations and a fixed terminal payoff. We require the stated symmetry of
the observations conditional on the prior used to define the score.

1. Let G be any finite permutation group on n positions, A nonnegative,
D(y)=mean_g A(gy)>0. Then T=A/D has mean 1 on every orbit. Fix a prefix p
of t revealed positions in any predetermined coordinate order. Sharp with
this terminal payoff means greatest at every prefix among processes safe
at all bounded stopping times and equal to T at n. The sharp value is the
infimum of the uniform conditional orbit mean of T over orbits permitting p.
Sufficiency follows by domination of the Doob process on each orbit.
Necessity: stop exactly at p if reached and at n otherwise. Every compatible
orbit assigns positive mass to the prefix. This is not an assertion that
the resulting process is a universal supermartingale.

2. Compute H inside G: preserve the observed position set and its coloring
by *exact observed vectors*. Let R(p,z)=mean_h A(h(p,z))/D(p,z). The set
of points of any orbit compatible with p is a union of H-orbits. The orbit
conditional mean is thus a weighted average of R. If future vectors can
be perturbed to avoid every observed value, this lower bound by inf_z R is
sharp for continuous A and positive D: with disjoint future values only H
can map a completed point to another with prefix p. Independent positive
rescaling of suffix vectors suffices for multilinear scores. Do not assume
that two proportional but different prefix values are the same color.

3. Let A(x)=sum_a c[a] product_i x_i[a_i], c>=0 nonzero, on positive vectors.
For any finite cone of admissible nonnegative rays, expand each suffix
vector in generators. Both numerator and denominator of R are multilinear
and nonnegative, so their ratio is a weighted average of ratios on tuples
of generators. Ignore zero denominators (their numerators vanish by H subset G).
Infimum over free positive vectors uses the standard basis by approximation.
For a finite observed alphabet the same computation is safe but ties can
make it nonsharp. For a product of full symmetric groups on disjoint blocks,
a prefix and a compatible orbit fix each remaining multiset, always one
H-orbit. Thus enumeration of remaining unordered groups is exact even with ties.
An arbitrary reveal order is covered by conjugation. Non-anticipating adaptive
coordinate choices can use the same argument on a realized branch if the
choice at each node depends only on already revealed coordinates.

4. Product groups with adaptive bags. Write Y_j for the j-th ordered block,
V_j for its bag, L_j for the number of distinct orders in that bag. Take a
fixed strictly positive probability model P on a finite alphabet. Static
null: for any joint distribution of the bags, conditionally on all bags the
orders are independent uniforms. Adaptive null: the next bag can be chosen
arbitrarily given all previous ordered blocks, but current order remains
uniform conditional on the observed past and current bag. It includes every
static null and permits feedback from previous orders to later bags.
Define
   T = P(Y_1:J) * product_j L_j / P(V_1:J),
   U = product_j [ P(Y_j | Y_<j,V_j) L_j ].
T is valid on the static null. U has conditional mean-one factors under
the larger adaptive null. T and U are each growth-optimal against P for
their own null among ALL terminal e-values: take the null distribution Q
that draws the bags as under P (respectively joint or given ordered past)
then uniform orders. The corresponding statistic is dP/dQ. Jensen gives
E_P log(E/(dP/dQ)) <= log E_Q E <= 0 for any competing e-variable E.
The two ratios and the exact price of the extra protection satisfy
   log(T/U)=sum_j log[P(V_j | Y_<j)/P(V_j | V_<j)],
   E_P log(T/U)=sum_j I_P(V_j; Y_<j | V_<j).
This is an application of conditional likelihood, Kelly growth and directed
information, not an assumption that realized scores have that ordering.
U at an intermediate boundary is already optimal for the truncated adaptive
problem. If T=U a.s., future bags give no additional order information under P.

5. To stop *inside* a block for U, multiply the previous product by the
infimum over possible completions of the conditional uniform-within-bag
mean of the current normalized factor. Under any adaptive null, future
blocks integrate to one and this is dominated by the conditional expectation
of U. Sharpness follows by stopping at a specified prefix and choosing any
compatible sequence of bags, even under the smaller static null. In contrast,
the realized boundary factor is not in general safe to hold constant while
a new block is partially visible and then update at block completion.
"""
from fractions import Fraction as F
from itertools import product,permutations
from collections import Counter,defaultdict
from math import prod

def block_group(widths):
    if any(k<1 for k in widths):raise ValueError
    start=0;choices=[]
    for length in widths:
        choices.append(list(permutations(range(start,start+length))))
        start+=length
    return tuple(sum(gs,())for gs in product(*choices))

def cyclic(n):
    return tuple(tuple((i+j)%n for i in range(n))for j in range(n))

def act(g,x):
    return tuple(x[j]for j in g)

def subgroup(group,prefix,pointwise=False):
    t=len(prefix)
    return tuple(g for g in group if (tuple(g[:t])==tuple(range(t)) if pointwise else
                     (all(j<t for j in g[:t]) and act(g[:t],prefix)==prefix)))

def product_score(terms):
    """A small nonnegative tensor. Row vectors may contain zeros at a limit."""
    if not terms or min(terms.values())<0 or not any(terms.values()):raise ValueError
    def evaluate(x):
        return sum(weight*prod(z[j]for z,j in zip(x,a,strict=True))for a,weight in terms.items())
    return evaluate

def mean(seq):
    z=list(seq)
    return sum(z,F(0))/len(z)

def local_ratio(group,score,prefix,z,pointwise=False):
    x=prefix+z
    den=mean(score(act(g,x))for g in group)
    if not den:return None
    h=subgroup(group,prefix,pointwise)
    return mean(score(act(g,x))for g in h)/den

def ray_min(group,score,prefix,rays,pointwise=False):
    m=len(group[0])-len(prefix)
    values=(local_ratio(group,score,prefix,z,pointwise)for z in product(rays,repeat=m))
    return min(v for v in values if v is not None)

def static(group,score,alphabet):
    """Direct finite enumeration, exact at every prefix including discrete ties."""
    n=len(group[0]);done=set();values={};orbits=[]
    for x in product(alphabet,repeat=n):
        if x in done:continue
        orbit=sorted(set(act(g,x)for g in group))
        if x not in orbit:raise ValueError('need a group')
        done.update(orbit);orbits.append(orbit)
        norm=mean(score(y)for y in orbit)
        if not norm:raise ValueError('zero bag mass')
        q=defaultdict(list)
        for y in orbit:
            for i in range(n+1):q[y[:i]].append(score(y)/norm)
        for p,u in q.items():
            v=mean(u);values[p]=min(values.get(p,v),v)
    return values,orbits

def snell(orbit,e):
    """Worst stop on a uniform finite orbit. Include every observation time."""
    vals={x:e[x]for x in orbit}
    for i in range(len(orbit[0])-1,-1,-1):
        groups=defaultdict(list)
        for x in orbit:groups[x[:i]].append(vals[x[:i+1]])
        vals={p:max(e[p],mean(v))for p,v in groups.items()}
    return vals[()]

def online_direct(prob,widths):
    """Causal factors as exact tables from positive unnormalised joint masses."""
    n=sum(widths)
    if min(prob.values())<=0 or any(len(v)!=n for v in prob):raise ValueError
    prefixes=Counter()
    for x,v in prob.items():
        for i in range(n+1):prefixes[x[:i]]+=v
    out={():F(1)};factors={}
    j=0
    for b in widths:
        # Within any fixed past, group next strings by their unordered bag.
        q=defaultdict(list)
        for p in prefixes:
            if len(p)==j+b:q[p[:j],tuple(sorted(p[j:]))].append(p)
        for (past,bag),paths in q.items():
            assert len(paths)==len(set(permutations(bag)))
            total=mean(prefixes[p]for p in paths)
            local=defaultdict(list)
            for p in paths:
                factors[p]=prefixes[p]/total
                for i in range(j+1,j+b+1):local[p[:i]].append(factors[p])
            for p,v in local.items():
                payoff=out[past]*mean(v)
                out[p]=min(out.get(p,payoff),payoff)
        j+=b
    return out

def adaptive_snell(widths,paths,process):
    """Maximize over both feedback choices of unordered groups and all stops."""
    j=sum(widths)
    vals={x:process[x]for x in paths}
    for b in reversed(widths):
        node=defaultdict(list)
        for x in vals:node[x[:-b],tuple(sorted(x[-b:]))].append(x)
        new={}
        for (p,_),group in node.items():
            weights={x:vals[x]for x in group}
            for i in reversed(range(j-b,j)):
                children=defaultdict(list)
                for x in group:children[x[:i]].append(weights[x[:i+1]])
                weights={q:max(process[q],mean(seq))for q,seq in children.items()}
            new[p]=max(new.get(p,weights[p]),weights[p])
        j-=b;vals=new
    return vals[()]
