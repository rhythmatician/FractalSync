"""Check the real-arithmetic generalized-sphere pullback for PR #347's D preset.
Finite double-precision diagnostic, not a certified geometry extractor.
"""
import numpy as np

CS = np.array([1.0084, 1., 1.0084])
C = np.array([1.97016, -.03052, -.1194])
SIZE = 1.06348
OFFSET = np.array([.55552, .48148, -.1852])
MN = np.array([1.4898, 1.95918, 1.10202])
DELTA = .00262
EYE = np.array([3.31065, 3.10625, 1.5466])

def lift(x):
    return np.r_[x @ x, x, 1.]

def similarity(s, Q, t):
    M = np.zeros((5, 5))
    M[0, 0] = s
    M[0, 1:4] = 2 * Q.T @ t
    M[0, 4] = t @ t / s
    M[1:4, 1:4] = Q
    M[1:4, 4] = t / s
    M[4, 4] = 1 / s
    return M

def inversion(k):
    M = np.zeros((5, 5))
    M[0, 4] = k
    M[1:4, 1:4] = np.eye(3)
    M[4, 0] = 1 / k
    return M

def inner(z):
    # Track the affine branch of pkMenger, including Offset translation.
    A, b = np.eye(3), -OFFSET.copy()
    z = z - OFFSET
    word = []
    def affine(Q, t):
        nonlocal z, A, b
        z = Q @ z + t
        A, b = Q @ A, Q @ b + t
    def sortabs():
        signs = np.where(z < 0, -1., 1.)
        affine(np.diag(signs), np.zeros(3))
        order = np.argsort(-z, kind='stable')
        affine(np.eye(3)[order], np.zeros(3))
        word.append((tuple(signs), tuple(order)))
    def foldz(h):
        yes = z[2] < h
        if yes:
            affine(np.diag([1., 1., -1.]), np.array([0., 0., 2*h]))
        word.append(bool(yes))
    sortabs(); foldz(1/3)
    n = 0
    for _ in range(5):
        if z @ z >= 100: break
        affine(3*np.eye(3), -2*MN)
        sortabs(); foldz(MN[2]/3)
        n += 1
    return (z[0]-MN[0])*3.**(-n), A[0]*3.**(-n), (b[0]-MN[0])*3.**(-n), tuple(word)

def branch(x):
    p = x.copy(); L = 1.; M = np.eye(5); word = []
    for _ in range(11):
        if np.max(np.abs(p)) >= 60: break
        sg = np.where(p > CS, 1, np.where(p < -CS, -1, 0))
        Q = np.diag(np.where(sg == 0, 1., -1.)); t = 2*sg*CS
        p = 2*np.clip(p, -CS, CS)-p
        M = similarity(1., Q, t) @ M
        r2 = p @ p
        k = max(SIZE/max(r2,1e-30),1.)
        if r2 <= 1e-30 and k > 1.:
            M = similarity(k, np.eye(3), np.zeros(3)) @ M; mode=2
        elif k > 1.:
            M = inversion(SIZE) @ M; mode=1
        else: mode=0
        p = p*k+C; L*=k
        M = similarity(1.,np.eye(3), C) @ M
        word.append((tuple(sg),mode))
    h,n,d,inner_word = inner(p)
    coeff = .5*np.r_[0.,n,d] @ M
    base = coeff.copy(); coeff[-1] -= DELTA
    return .5*h/L-DELTA, coeff, base, tuple(word), inner_word, L

def evaluate():
    rng=np.random.default_rng(283)
    points=np.r_[rng.uniform(-5,5,(3000,3)), EYE+rng.uniform(-1.5,1.5,(3000,3))]
    errs=[]; discerrs=[]; branches=set(); localerrs=[]; bad=0; discr=[]; mag=[]; localmatches=0
    for x in points:
        field, q, base, word, iw, L = branch(x)
        pred=q@lift(x)
        errs.append(abs(pred-field)); mag.append(np.max(np.abs(q)))
        disc=base[1:4]@base[1:4]-4*base[0]*base[-1]
        discerrs.append(abs(disc-.25))
        discr.append(q[1:4]@q[1:4]-4*q[0]*q[-1])
        branches.add((word,iw))
        # Same-branch local interpolation check, independent sample-point iteration.
        y=x+rng.normal(0,1e-5,3)
        f2,q2,b2,w2,i2,L2=branch(y)
        if w2==word and i2==iw:
            localmatches+=1; localerrs.append(abs(q@lift(y)-f2))
    for name, arr in [('field absolute error',errs), ('unoffset discriminant absolute error',discerrs), ('same-branch perturbation absolute error',localerrs), ('coefficient magnitude',mag), ('offset discriminant',discr)]:
        print(name, 'min/median/p95/p99/max', np.quantile(arr,[0,.5,.95,.99,1]))
    print('samples', len(points), 'distinct full itineraries',len(branches), 'same-branch perturbations',localmatches, 'negative offset discriminants', np.count_nonzero(np.array(discr)<0))
if __name__=='__main__': evaluate()
