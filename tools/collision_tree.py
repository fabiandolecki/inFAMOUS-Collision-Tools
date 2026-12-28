"""Collision solids of inFAMOUS (2009): read them, ask them what the game asks, and build new ones.   by Steammaker212 (Discord: Steam_DuB)
  python tools/collision_tree.py FILE [BASE]    every collision record in a block of big-endian data whose pointers count from BASE (0: from its start, as in the payload of an XPP), each checked
  python tools/collision_tree.py --test         builds solids from boxes and wedges, writes them as a record, reads that back and compares every answer with the plain mathematics
As a module:  recs = find(data);  s = Solid(data, recs[0]);  s.solid(p);  s.line(a, b);  data, record = build([box(...), ...])
The layout of the record was worked out by fabiandolecki (inFAMOUS-Collision-Tools); what the tree means, and the special leaves, come from the game's own functions 0x369118 and 0x369B30 of
BCUS98119 1.01. Needs Python 3 and NumPy. Holds nothing of the game's."""
import struct, sys
import numpy as np
AIR, SOLID, BIG = -1, -1, 1e10

class Solid:
    """One record of 0x70 bytes. planes n.p = d; tree of {plane, child behind, child in front}, the walk starts at node `root` (2); no child behind: solid, no child in front: air"""
    def __init__(s, data, at, base=0):
        w = struct.unpack_from(">28I", data, at); g = lambda p, n, t, k: np.frombuffer(data, t, n * k, p - base).reshape(n, k) if n else np.zeros((0, k), t)
        s.at = at; s.centre = np.array(struct.unpack_from(">3f", data, at)); s.radius = struct.unpack_from(">f", data, at + 12)[0]; s.faces = w[14]; s.name = w[23]
        s.points = g(w[4], w[5], ">f4", 3).astype(float); s.edges = g(w[6], w[7], ">u2", 2).astype(int); s.face = g(w[8], w[14] + 1, ">u2", 3).astype(int)
        s.surfaces = [struct.unpack_from(">IIIIffI", data, w[10] - base + 28 * i) for i in range(w[11])]
        s.planes = g(w[12], w[13], ">f4", 4).astype(float); s.tree = g(w[17], w[18], ">i2", 3).astype(int); s.root = struct.unpack_from(">h", data, at + 0x54)[0]
    def loops(s, j):
        """The outlines of face j. Tag FFFF starts one; a face can have several. A face with fewer than three points is only there for its plane, which the tree needs"""
        r = s.edges[s.face[j, 0]:s.face[j + 1, 0]]; at = [i for i in range(len(r)) if r[i, 1] == 0xFFFF] or [0]; out = []
        for a, b in zip(at, at[1:] + [len(r)]):
            v = r[a:b, 0].tolist(); v = v[:-1] if len(v) > 1 and v[0] == v[-1] else v
            if len(v) > 2: out.append(v)
        return out
    def solid(s, p):
        """Is this point (in the record's own space) inside?"""
        k = s.root
        while True:
            pl, behind, front = s.tree[k]; pl &= 0xFFFF; ahead = s.planes[pl, :3] @ p - s.planes[pl, 3] > 0; k = front if ahead else behind
            if k < 0: return not ahead
    def line(s, a, b):
        """What the game's line query gives: the solid stretches from a to b as (start 0..1, end 0..1, face hit at the start or -1)"""
        a = np.asarray(a, float); b = np.asarray(b, float); out = []; pile = [(s.root, 0., 1., -1)]
        while pile:
            k, t0, t1, hit = pile.pop(); inside = False
            while k >= 0:
                pl, behind, front = s.tree[k]; pl &= 0xFFFF; n = s.planes[pl]; da = n[:3] @ a - n[3]; db = n[:3] @ b - n[3]
                if not (da > 0 > db or da < 0 < db): inside = not (da > 0 or db > 0); k = behind if inside else front; continue
                t = da / (da - db); first, then = (front, behind) if da > 0 else (behind, front)
                if t <= t0: k = then; inside = da > 0; continue
                if t >= t1: k = first; inside = da < 0; continue
                if then >= 0 or da > 0: pile.append((then, t, t1, pl) if then >= 0 else (-2, t, t1, pl))
                k, t1, inside = first, t, da < 0
            if k == -2: inside = True
            if inside:
                if out and abs(out[-1][1] - t0) < 1e-9: out[-1] = (out[-1][0], t1, out[-1][2])
                else: out.append((t0, t1, hit))
        return out
    def check(s):
        """Everything that has to hold; a list of what does not"""
        bad = []; n = s.faces; L = s.planes
        if len(L) != n + 2 or s.root != 2 or len(s.tree) < 3: return ["counts or root"]
        if tuple(L[n]) != (0, 0, 0, BIG) or tuple(L[n + 1]) != (0, 0, 0, -BIG): bad.append("the two extra planes")
        if s.tree[0].tolist() != [n, -1, -1] or s.tree[1].tolist() != [n + 1, -1, -1]: bad.append("nodes 0 and 1")
        if np.abs((L[:n, :3] ** 2).sum(1) - 1).max(initial=0) > 1e-3: bad.append("a normal is not of length 1")
        if (s.tree[2:, 0] & 0xFFFF).max(initial=0) > n + 1 or s.tree[:, 1:].max(initial=0) >= len(s.tree): bad.append("a node points outside")
        k = np.arange(len(s.tree)); c = s.tree[2:, 1:]
        if ((c >= 0) & (c <= k[2:, None])).any(): bad.append("a child does not come after its parent")
        for j in range(n):
            for v in s.loops(j):
                if max(v) >= len(s.points): bad.append("face %d: no such point" % j); break
                if np.abs(s.points[v] @ L[j, :3] - L[j, 3]).max() > .05: bad.append("face %d: a point off its plane" % j); break
            if s.face[j, 2] >= len(s.surfaces): bad.append("face %d: no such surface" % j)
        return bad

def find(data, base=0):
    """Places of all records: the pointer to the planes twice, slots = faces + 2, stride 16"""
    v = np.frombuffer(data, ">u4", len(data) // 4); m = len(v) - 28
    if m <= 0: return []
    i = np.nonzero((v[12:m + 12] == v[15:m + 15]) & (v[12:m + 12] > base) & (v[13:m + 13] == v[14:m + 14] + 2) & ((v[16:m + 16] & 0xFFFF) == 16) & ((v[16:m + 16] >> 16) == v[13:m + 13]) & (v[5:m + 5] > 3))[0]
    return [4 * int(k) for k in i]

# ---- building
def hull(points, faces):
    """A convex solid from its corners and faces (each a list of corner numbers, counter-clockwise from outside)"""
    P = np.asarray(points, float); out = []
    for f in map(list, faces):
        n = sum(np.cross(P[f[i]] - P[f[0]], P[f[i + 1]] - P[f[0]]) for i in range(1, len(f) - 1)); n = n / np.linalg.norm(n); out.append((f, n, float(np.mean(P[f] @ n))))
    c = P.mean(0)
    assert all(n @ c < d for _, n, d in out), "a face looks inwards"; assert all((P @ n <= d + .02).all() for _, n, d in out), "not convex"
    return P, out
def box(lo, hi):
    (a, b, c), (x, y, z) = lo, hi; P = [(a, b, c), (x, b, c), (x, y, c), (a, y, c), (a, b, z), (x, b, z), (x, y, z), (a, y, z)]
    return hull(P, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
def build(solids, name=0xFFFFFFFF, surface=(0xFFFFFFFF, 0xFFFFFFFF, 0x01010000, 0xFFFFFFFF, -1., -1., 2), base=0):
    """One record out of convex solids (they may overlap). Gives (bytes, place of the record in them); pointers count from `base`"""
    pts = []; planes = []; desc = []; edges = []; own = []
    for P, F in solids:
        o = len(pts); f0 = len(planes); pts += P.tolist(); side = {}
        for j, (f, n, d) in enumerate(F):
            for a, b in zip(f, f[1:] + f[:1]): side[a, b] = f0 + j
        for j, (f, n, d) in enumerate(F):
            desc.append((len(edges), o + f[0], 0)); edges.append((o + f[0], 0xFFFF)); planes.append((*n, d))
            edges += [(o + b, side[b, a]) for a, b in zip(f, f[1:] + f[:1])]      # a convex solid has only outer edges: bit 15 stays clear
        own.append((P, list(range(f0, len(planes)))))
    n = len(planes); desc.append((len(edges), 0, 0)); L = np.array(planes); tree = [[n, -1, -1], [n + 1, -1, -1]]
    of = np.concatenate([[i] * len(q) for i, (_, q) in enumerate(own)]); D = [(P @ L[:, :3].T - L[:, 3]) for P, _ in own]
    lo = np.array([x.min(0) for x in D]); hi = np.array([x.max(0) for x in D])      # how far every solid reaches behind and in front of every plane
    def grow(rest, left):      # rest: solids that reach into this part of space; left: for each the planes not cut along yet
        if not len(rest): return -1
        k = np.concatenate([left[i] for i in rest]); k = k[:: max(1, len(k) // 256)]; ahead = (hi[np.ix_(rest, k)] > 1e-3).sum(0); after = (lo[np.ix_(rest, k)] < -1e-3).sum(0)
        k = int(k[np.argmin(4 * (ahead + after - len(rest)) + np.maximum(ahead, after))])      # the plane that cuts few solids in two and leaves little on either side
        at = len(tree); tree.append([k, 0, 0]); l = dict(left); l[of[k]] = left[of[k]][left[of[k]] != k]
        tree[at][1] = -1 if not len(l[of[k]]) else grow(rest[lo[rest, k] < -1e-3], l); tree[at][2] = grow(rest[hi[rest, k] > 1e-3], l); return at
    sys.setrecursionlimit(100000); grow(np.arange(len(own)), {i: np.array(q) for i, (_, q) in enumerate(own)})
    for what, many, most in (("points", len(pts), 65535), ("edge entries", len(edges), 65535), ("faces", n, 32765), ("tree nodes", len(tree), 32767)):
        if many > most: raise ValueError("%d %s, %d fit into one record: split it" % (many, what, most))
    A = np.array(pts); c = (A.min(0) + A.max(0)) / 2; r = float(np.sqrt(((A - c) ** 2).sum(1).max())); out = bytearray(0x70); put = lambda b, to: (out.extend(b"\0" * (-len(out) % to)), len(out), out.extend(b))[1] + base
    p_pl = put(struct.pack(">%df" % (4 * n + 8), *L.astype(">f4").ravel(), 0, 0, 0, BIG, 0, 0, 0, -BIG), 16); p_pt = put(A.astype(">f4").tobytes(), 4); p_ed = put(np.array(edges, ">u2").tobytes(), 4); p_fa = put(np.array(desc, ">u2").tobytes(), 4)
    p_su = put(struct.pack(">IIIIffI", *surface), 4); p_tr = put(np.array(tree, ">i2").tobytes(), 4)
    struct.pack_into(">4f12I2H", out, 0, *c, r, p_pt, len(pts), p_ed, len(edges), p_fa, n, p_su, 1, p_pl, n + 2, n, p_pl, n + 2, 16)
    struct.pack_into(">4Ih", out, 0x44, p_tr, len(tree), 5, len(tree), 2); struct.pack_into(">4I", out, 0x5C, name, 3, 0xFFC00000, 0xFFFFFFFF)      # +6C, the wrapper, is for whoever puts it into a package
    out.extend(b"\0" * (-len(out) % 16)); return bytes(out), 0

def test():
    rng = np.random.default_rng(7); most = 0
    for go in range(40):
        S = []
        for _ in range(int(rng.integers(1, 26))):
            lo = rng.uniform(-900, 700, 3); size = rng.uniform(20, 500, 3); P, F = box(lo, lo + size)
            if rng.random() < .5:      # turned, and with a slanted roof
                t = rng.uniform(0, 6.28); M = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]); Q = P.copy(); Q[[4, 7], 2] += size[2] * rng.uniform(0, .8); P, F = hull(Q @ M, [f for f, _, _ in F])
            S.append((P, F))
        d, at = build(S); assert find(d) == [at]; s = Solid(d, at); bad = s.check(); assert not bad, bad; most = max(most, len(s.tree))
        inside = lambda p, e=0.: any(all(n @ p <= dd + e for _, n, dd in F) for _, F in S)
        for p in rng.uniform(-1100, 1300, (400, 3)):
            if inside(p, .01) == inside(p, -.01): assert s.solid(p) == inside(p)
        for a, b in rng.uniform(-1400, 1600, (25, 2, 3)):
            T = np.linspace(0, 1, 60); g = s.line(a, b)
            for x in T:
                q = a + (b - a) * x
                if inside(q, .05) == inside(q, -.05) and all(min(abs(x - u), abs(x - v)) > 1e-5 for u, v, _ in g): assert any(u <= x <= v for u, v, _ in g) == inside(q), (go, x, g)
            for u, v, f in g:
                if f >= 0: assert abs((a + (b - a) * u) @ s.planes[f, :3] - s.planes[f, 3]) < .05
    print("40 records out of 1 to 25 solids: 16,000 points and 1,000 lines answered as by plain mathematics; largest tree %d nodes" % most)

if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]: test(); sys.exit()
    if len(sys.argv) < 2: sys.exit(__doc__)
    d = open(sys.argv[1], "rb").read(); base = int(sys.argv[2], 0) if len(sys.argv) > 2 else 0; ok = 0; R = find(d, base)
    for at in R:
        try: s = Solid(d, at, base); bad = s.check()
        except (ValueError, struct.error) as e: print("%08X cannot be read: %s" % (at, e)); continue
        ok += not bad; print("%08X name %d centre %s radius %.0f, %d faces, %d nodes, %d surfaces%s" % (at, s.name, s.centre.round(0).tolist(), s.radius, s.faces, len(s.tree), len(s.surfaces), "" if not bad else ": " + "; ".join(bad[:3])))
    print("%d records, %d without a fault" % (len(R), ok))
