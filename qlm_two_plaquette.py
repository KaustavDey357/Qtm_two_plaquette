"""
U(1) quantum link model (spin-1/2 links) on a 2-plaquette lattice.

Sites (col,row):   (0,1)--h2--(1,1)--h3--(2,1)
                     v0        v1        v2
                   (0,0)--h0--(1,0)--h1--(2,0)

Links are oriented along +x / +y.  Each link is a spin-1/2:
    E = S^z = +-1/2,  U = S^+,  U^dag = S^-
Bit 1 = E=+1/2 (arrow along orientation), bit 0 = E=-1/2 (arrow against it).

H = -J * sum_p (U_p + U_p^dag)  +  lam * sum_p (U_p + U_p^dag)^2
    kinetic (flip)                 potential (counts flippable plaquettes)

Gauss law: G_x = (E out of x) - (E into x) - q_x = 0.
Degree-3 sites cannot satisfy div E = 0 with +-1/2 fluxes, so they carry a
staggered background charge q_x = +-1/2; corner sites (degree 2) have q = 0.
"""
import itertools
import numpy as np

J, LAM = 1.0, 0.5

# ---------- geometry ----------
sites = [(i, j) for j in range(2) for i in range(3)]
links = [((0,0),(1,0)), ((1,0),(2,0)),      # h0, h1  (bottom)
         ((0,1),(1,1)), ((1,1),(2,1)),      # h2, h3  (top)
         ((0,0),(0,1)), ((1,0),(1,1)), ((2,0),(2,1))]  # v0, v1, v2
names = ["h0", "h1", "h2", "h3", "v0", "v1", "v2"]
L = {n: k for k, n in enumerate(names)}

# plaquette p: (bottom, right, top, left) links; U_p = U_b U_r U^dag_t U^dag_l
plaq = [("h0", "v1", "h2", "v0"),
        ("h1", "v2", "h3", "v1")]

def charge(site):
    deg = sum(site in l for l in links)
    if deg % 2 == 0:
        return 0.0
    return 0.5 * (-1) ** (site[0] + site[1])

# ---------- state display ----------
def draw(bits):
    a = lambda n, up, dn: up if bits[L[n]] else dn
    h = lambda n: a(n, "→", "←")
    v = lambda n: a(n, "↑", "↓")
    return (f"  o-{h('h2')}-o-{h('h3')}-o\n"
            f"  {v('v0')}   {v('v1')}   {v('v2')}\n"
            f"  o-{h('h0')}-o-{h('h1')}-o")

def label(bits):
    return "".join(map(str, bits))

# ---------- operators on basis states ----------
def S_plus(bits, k):
    if bits[k] == 1: return None
    b = list(bits); b[k] = 1; return tuple(b)

def S_minus(bits, k):
    if bits[k] == 0: return None
    b = list(bits); b[k] = 0; return tuple(b)

def apply_chain(bits, ops):
    """ops = [(function, link_index), ...] applied right to left."""
    for f, k in reversed(ops):
        bits = f(bits, k)
        if bits is None:
            return None
    return bits

def Up(p, bits, dagger=False):
    b, r, t, l = (L[n] for n in plaq[p])
    ops = [(S_plus, b), (S_plus, r), (S_minus, t), (S_minus, l)]
    if dagger:
        ops = [(S_minus, b), (S_minus, r), (S_plus, t), (S_plus, l)]
    return apply_chain(bits, ops)

def add(state, bits, amp):
    if bits is not None:
        state[bits] = state.get(bits, 0) + amp

def kinetic(state):
    out = {}
    for bits, a in state.items():
        for p in range(2):
            add(out, Up(p, bits), -J * a)
            add(out, Up(p, bits, True), -J * a)
    return out

def potential(state):
    """lam * sum_p (U_p + U_p^dag)^2 = lam * (number of flippable plaquettes)."""
    out = {}
    for bits, a in state.items():
        for p in range(2):
            for d1 in (False, True):
                mid = Up(p, bits, d1)
                for d2 in (False, True):
                    add(out, Up(p, mid, d2) if mid else None, LAM * a)
    return out

def show(state, title):
    print(f"{title}")
    if not state:
        print("   = 0")
    for bits, a in sorted(state.items()):
        print(f"   {a:+.3f} |{label(bits)}>")

# ---------- Gauss law and physical basis ----------
def gauss_ok(bits):
    E = {l: (0.5 if bits[k] else -0.5) for k, l in enumerate(links)}
    for s in sites:
        div = sum(E[l] for l in links if l[0] == s) - sum(E[l] for l in links if l[1] == s)
        if abs(div - charge(s)) > 1e-12:
            return False
    return True

all_states = list(itertools.product([0, 1], repeat=7))
phys = [s for s in all_states if gauss_ok(s)]
idx = {s: i for i, s in enumerate(phys)}
print(f"Total states 2^7 = {len(all_states)}, Gauss-law-satisfying = {len(phys)}")

# sanity: H must not leave the physical subspace
for s in phys:
    for st in (kinetic({s: 1}), potential({s: 1})):
        assert all(b in idx for b in st), "H leaked out of the Gauss-law sector"
print("Check passed: kinetic and potential terms keep states gauge invariant.\n")

# ---------- 1. Operator action on a chosen state ----------
# pick a physical state where plaquette 0 circulates in the flippable way
demo = next(s for s in phys if Up(0, s) is not None)
print("=" * 60)
print("1) Applying H term by term to one physical state")
print("=" * 60)
print(draw(demo)); print()
show({demo: 1.0}, "|psi> =")
print()
for p in range(2):
    show({Up(p, demo): 1.0} if Up(p, demo) else {}, f"U_{p}  |psi> =")
    show({Up(p, demo, True): 1.0} if Up(p, demo, True) else {}, f"U_{p}^dag |psi> =")
print()
show(kinetic({demo: 1.0}), "H_kin |psi> = -J sum_p (U_p + U_p^dag)|psi> =")
print()
show(potential({demo: 1.0}), "H_pot |psi> = lam sum_p (U_p + U_p^dag)^2 |psi> =")
flipped = Up(0, demo)
if flipped:
    print("\nFlipped partner of plaquette 0:")
    print(draw(flipped))

# ---------- 2. Build H and diagonalise ----------
n = len(phys)
H = np.zeros((n, n))
for s in phys:
    col = {s: 1.0}
    for term in (kinetic, potential):
        for b, a in term(col).items():
            H[idx[b], idx[s]] += a
assert np.allclose(H, H.T)
E, V = np.linalg.eigh(H)

print("\n" + "=" * 60)
print(f"2) H in the physical subspace ({n}x{n}), J={J}, lambda={LAM}")
print("=" * 60)
print("Basis:")
for s in phys:
    print(f"   {idx[s]:2d}: |{label(s)}>")
print("\nEigenvalues:", np.round(E, 4))

# ---------- 3. Show one flip generating an eigenvalue ----------
print("\n" + "=" * 60)
print("3) Flip pairs -> energy eigenstates")
print("=" * 60)
done = set()
for s in phys:
    t = Up(0, s) or Up(1, s) or Up(0, s, True) or Up(1, s, True)
    if t is None or s in done: continue
    done |= {s, t}
    pair = [idx[s], idx[t]]
    sub = H[np.ix_(pair, pair)]
    w, v = np.linalg.eigh(sub)
    print(f"\nPair |{label(s)}>  <->  |{label(t)}>")
    print(draw(s)); print("   <-->"); print(draw(t))
    print(f"   2x2 block of H:\n{np.round(sub, 3)}")
    print(f"   diagonals       = {sub[0,0]:.3f}, {sub[1,1]:.3f}  (lam x number of flippable plaquettes)")
    print(f"   off-diagonal    = {sub[0,1]:.3f}  (-J from the flip)")
    print(f"   energies of this 2x2 block = {np.round(w, 4)}  (full 3-state chain differs: see section 4)")
    if len(done) >= 6: break

# ---------- 4. Verify H psi = E psi for each eigenvector ----------
print("\n" + "=" * 60)
print("4) Residual check |H v - E v| for every eigenpair")
print("=" * 60)
for k in range(n):
    r = np.linalg.norm(H @ V[:, k] - E[k] * V[:, k])
    comp = ", ".join(f"{V[i,k]:+.3f}|{label(phys[i])}>" for i in range(n) if abs(V[i,k]) > 1e-9)
    print(f"E = {E[k]:+.4f}  residual={r:.1e}   {comp}")

print("\nChain structure: |A> -J- |B> -J- |C>, H = [[lam,-J,0],[-J,2lam,-J],[0,-J,lam]]")
print(f"Antisymmetric state (A-C)/sqrt2 decouples from B: E = lam = {LAM}")
