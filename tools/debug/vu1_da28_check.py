#!/usr/bin/env python3
"""Issue 101 phase 0: decode the da28 (characters/soldiers) VU1 program's inputs from captured runs and check them
against the GIF packets the program sent. Game data stays local.
usage: PS2X_BENCH_GIF_DUMP=<gifprefix> dw5xl_vu1_lift_test benchfast <prefix> <n> 1
       vu1_da28_check.py <prefix> <gifprefix> <n>"""
import struct, sys, numpy as np

def load(cap, gif):
    st = open(cap + '.state', 'rb').read(); d = open(cap + '.data', 'rb').read()
    vf = np.array(struct.unpack_from('<128f', st, 0)).reshape(32, 4)
    off = 512 + 64 + 16 + 16 + 16 + 8 + 6; off = (off + 3) // 4 * 4
    top = struct.unpack_from('<I', st, off)[0]
    g = open(gif, 'rb').read()
    return vf, d, top, g

def qf(d, a): return np.array(struct.unpack_from('<4f', d, (a & 0x3ff) * 16))
def qi(d, a): return struct.unpack_from('<4i', d, (a & 0x3ff) * 16)
def mat(d, b): return np.array([qf(d, b + 296 + i) for i in range(4)]).T   # columns -> 4x4 acting on column vectors
def lrow(d, b): return np.array([qf(d, b + 16 + i)[0] for i in range(3)])   # light direction in bone space (x lanes)

def decode(vf, d, top):
    count = qi(d, top + 3)[0] & 0x7fff
    p = top + 4; verts = []
    for _ in range(count):
        h = qi(d, p); st = qf(d, p)[:2]; nb = h[3]; p += 1
        clip = np.zeros(4); ndotl = 0.0; bones = []
        for _k in range(nb):
            nrm = qf(d, p)[:3]; b = qi(d, p)[3]; pos = qf(d, p + 1); p += 2
            clip += mat(d, b) @ pos; ndotl += lrow(d, b) @ nrm; bones.append((b, pos[3]))
        verts.append(dict(st=st, clip=clip, ndotl=ndotl, bones=bones, flag=h[2]))
    return verts

def gif_vertices(g):
    out = []; off = 0
    while off + 4 <= len(g):
        size = struct.unpack_from('<I', g, off)[0]; off += 4; pk = g[off:off + size]; off += size; p = 0
        while p + 16 <= len(pk):
            lo, hi = struct.unpack_from('<QQ', pk, p); nloop = lo & 0x7fff; eop = (lo >> 15) & 1; flg = (lo >> 58) & 3
            nreg = (lo >> 60) & 15 or 16; regs = [(hi >> (4 * i)) & 15 for i in range(nreg)]; p += 16
            for _ in range(nloop if flg == 0 else 0):
                v = {}
                for r in regs:
                    a, b = struct.unpack_from('<QQ', pk, p); p += 16
                    if r == 2:  # PACKED ST: S, T, Q
                        v['st'] = struct.unpack_from('<2f', pk, p - 16); v['q'] = struct.unpack_from('<f', pk, p - 8)[0]
                    if r == 4: x, y, z = struct.unpack_from('<3I', pk, p - 16); v['xyz'] = (x & 0xffff, y & 0xffff, z)
                if 'xyz' in v: out.append(v)
            if flg != 0: p += (nloop * nreg * 8 if flg == 1 else nloop * 16)
            if eop: break
    return out

if __name__ == '__main__':
    prefix, gifprefix, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    total = good = 0; worst = 0
    for r in range(n):
        vf, d, top, g = load(f'{prefix}.{r}', f'{gifprefix}.{r}.gif')
        vs = decode(vf, d, top); gv = gif_vertices(g)
        if len(vs) != len(gv):
            print(f'run {r}: {len(vs)} decoded vs {len(gv)} sent'); continue
        for v, o in zip(vs, gv):
            c = v['clip']; sx, sy = c[0] / c[3] * 16, c[1] / c[3] * 16
            err = max(abs(sx - o['xyz'][0]), abs(sy - o['xyz'][1])) / 16  # pixels
            total += 1; good += err <= 1.0; worst = max(worst, err)
    print(f'{good}/{total} vertices within 1 pixel; worst {worst:.3f} px')
