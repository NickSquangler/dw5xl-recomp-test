#!/usr/bin/env python3
"""Issue 101 phase 0: decode the battle actor VU1 program (code image c93b67a8.../8c315034..., entry 0x0800) from
captured runs and check it against the GIF packets it sent (PS2X_BENCH_GIF_DUMP). Game data stays local.
Input (at TOP): qw0.x = batch count; per batch: a GIF tag qw (.x & 0x7fff = n vertices), then n positions (xyz),
n normals (xyz), n colours, n texture coordinates (s, t, -, w); the clip matrix is vf1-vf4 (columns, set by the
program at 0x0040/0x0230), the light rows vf5-vf7, light colours vf8-vf11.
usage: vu1_actor_check.py <capture prefix> <gif prefix> <count>"""
import struct, sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from vu1_da28_check import gif_vertices

def qf(d, a): return np.array(struct.unpack_from('<4f', d, (a & 0x3ff) * 16))
def qi(d, a): return struct.unpack_from('<4i', d, (a & 0x3ff) * 16)
STATE_TOP = (512 + 64 + 16 + 16 + 16 + 8 + 6 + 3) // 4 * 4
STATE_PC = 512 + 64 + 16 + 16

def decode(st, d):
    vf = np.array(struct.unpack_from('<128f', st, 0)).reshape(32, 4)
    top, = struct.unpack_from('<I', st, STATE_TOP)
    M = np.array([vf[1], vf[2], vf[3], vf[4]]).T
    batches = qi(d, top)[0]; p = top + 1; out = []
    for _ in range(max(batches, 1)):
        n = qi(d, p)[0] & 0x7fff; p += 1
        pos = [qf(d, p + i)[:3] for i in range(n)]; nrm = [qf(d, p + n + i)[:3] for i in range(n)]
        col = [qf(d, p + 2 * n + i) for i in range(n)]; uv = [qf(d, p + 3 * n + i)[:2] for i in range(n)]
        out.append(dict(M=M, pos=pos, nrm=nrm, col=col, uv=uv)); p += 4 * n
    return out

if __name__ == '__main__':
    prefix, gifprefix, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    total = good = 0; worst = 0.0; runs = 0
    for r in range(n):
        st = open(f'{prefix}.{r}.state', 'rb').read(); d = open(f'{prefix}.{r}.data', 'rb').read()
        if struct.unpack_from('<I', st, STATE_PC)[0] != 0x800: continue
        gv = gif_vertices(open(f'{gifprefix}.{r}.gif', 'rb').read())
        vs = [(b['M'], p) for b in decode(st, d) for p in b['pos']]
        if len(vs) != len(gv):
            print(f'run {r}: {len(vs)} decoded vs {len(gv)} sent'); continue
        runs += 1
        for (M, p), o in zip(vs, gv):
            if o.get('q', 1.0) < 1e-30:
                continue  # a vertex the program pushed out of view (behind or at the camera): not drawn
            c = M @ np.append(p, 1.0); sx, sy = c[0] / c[3] * 16, c[1] / c[3] * 16
            # GS coordinates are 16-bit 12.4 fixed point: off-screen vertices wrap modulo 4096 pixels.
            wrap = lambda e: abs((e + 32768) % 65536 - 32768)
            err = max(wrap(sx - o['xyz'][0]), wrap(sy - o['xyz'][1])) / 16
            total += 1; good += err <= 1.0; worst = max(worst, err)
    print(f'{runs} runs: {good}/{total} drawn vertices within 1 pixel; worst {worst:.3f} px')
