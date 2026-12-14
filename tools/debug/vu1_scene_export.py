#!/usr/bin/env python3
"""Issue 101 phase 0: one battle frame's characters, soldiers and officers (the da28 and battle actor VU1 program
families) as a glTF scene in the camera's view space, from VU1 run captures (PS2X_VU1_RUN_CAPTURE=<prefix>,
_FROM=key, F11).
usage: vu1_scene_export.py <capture prefix> <out.gltf|out.glb> [<gif prefix>]
(reads <prefix>.bundle or <prefix>.N.code/.data/.state/.tick; with the runs' XGKICK packets, <gif prefix>.N.gif, every
other program's triangles are rebuilt from what it drew, with the frame's projection)
Game-derived output: keep it local."""
import glob, json, struct, sys, base64, numpy as np

# A program is recognised by its own code, whatever else the 16 KB microcode image holds.
DA28 = (0x0010, 0x0950, 0x0064f9db3e75f3eb)     # characters/soldiers: entry, code range, FNV-1a of that range
ACTOR = (0x0800, 0x0c50, 0x8bdbf87a5cdf5932)    # scenery ("battle actor" in the lift tables)

def fnv(b):
    h = 1469598103934665603
    for x in b: h = ((h ^ x) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h

def qf(d, a): return np.array(struct.unpack_from('<4f', d, (a & 0x3ff) * 16))
def qi(d, a): return struct.unpack_from('<4i', d, (a & 0x3ff) * 16)

def split(M):
    """M = P @ [s*R | t] with P = [[fx,0,cx,0],[0,fy,cy,0],[0,0,a,b],[0,0,1,0]] (w = view depth), R a rotation and s
    the model's scale (1 for bones). Returns s*R, t and (fx, fy, cx, cy)."""
    rw = M[3, :3]; tw = M[3, 3]; sc = np.linalg.norm(rw); u = rw / sc
    cx = M[0, :3] @ u / sc; cy = M[1, :3] @ u / sc
    rx = M[0, :3] - cx * rw; ry = M[1, :3] - cy * rw
    fx = np.linalg.norm(rx) / sc; fy = np.linalg.norm(ry) / sc
    SR = np.array([rx / fx, ry / fy, rw]); t = np.array([(M[0, 3] - cx * tw) / fx, (M[1, 3] - cy * tw) / fy, tw])
    za = M[2, :3] @ u / sc; zb = M[2, 3] - za * tw       # clip z = za * w + zb (GS Z = 16 * clip z / w)
    return SR, t, (fx, fy, cx, cy, za, zb)

def run_mesh(d, top, vf):
    count = qi(d, top + 3)[0] & 0x7fff; p = top + 4
    pos, nrm, uv, col, adc = [], [], [], [], []
    bone = {}
    for _ in range(count):
        h = qi(d, p); st = qf(d, p)[:2]; nb = h[3]; p += 1
        v = np.zeros(3); n = np.zeros(3); ndotl = 0.0
        for _k in range(nb):
            nn = qf(d, p)[:3]; b = qi(d, p)[3]; pp = qf(d, p + 1); p += 2
            if b not in bone:
                M = np.array([qf(d, b + 296 + i) for i in range(4)]).T
                L = np.array([qf(d, b + 16 + i)[0] for i in range(3)])
                bone[b] = split(M) + (L,)
            R, t, cam, L = bone[b]
            v += R @ pp[:3] + t * pp[3]; n += R @ nn; ndotl += L @ nn
        c = np.clip(vf[12][:3] * max(ndotl, 0.0) + vf[15][:3], 0, 255) / 255.0
        pos.append(v); nrm.append(n / (np.linalg.norm(n) or 1)); uv.append(st); col.append(c); adc.append(h[2] & 0x8000)
    tris = []
    for i in range(2, len(pos)):
        if adc[i]: continue
        tris.append((i - 2, i - 1, i) if i % 2 == 0 else (i - 1, i - 2, i))
    cams = [b[2] for b in bone.values()]
    return pos, nrm, uv, col, tris, cams

def actor_mesh(d, top, vf):
    """Battle actor program (entry 0x0800): one clip matrix (vf1-vf4) per run, triangle lists; see vu1_actor_check."""
    M = np.array([vf[1], vf[2], vf[3], vf[4]]).T
    R, t, cam = split(M)
    L = np.array([vf[5][:3], vf[6][:3], vf[7][:3]])      # light rows (model space)
    batches = qi(d, top)[0]; p = top + 1
    pos, nrm, uv, col = [], [], [], []
    for _ in range(max(batches, 1)):
        n = qi(d, p)[0] & 0x7fff; p += 1
        for i in range(n):
            pp = qf(d, p + i)[:3]; nn = qf(d, p + n + i)[:3]
            pos.append(R @ pp + t); m = R @ nn; nrm.append(m / (np.linalg.norm(m) or 1))  # R: scaled rotation
            lit = np.clip(L @ nn, 0, None)
            c = np.clip(vf[8][:3] * lit[0] + vf[9][:3] * lit[1] + vf[10][:3] * lit[2] + vf[11][:3], 0, 255) / 255.0
            col.append(c); uv.append(qf(d, p + 3 * n + i)[:2])
        p += 4 * n
    tris = []
    for i in range(0, len(pos) - 2, 3):
        a, b, c = pos[i], pos[i + 1], pos[i + 2]
        if min(a[2], b[2], c[2]) > 1.0:          # in front of the camera
            tris.append((i, i + 1, i + 2))
    return pos, nrm, uv, col, tris, [cam]

def gif_triangles(g):
    """Triangles drawn by a run's XGKICK packets (PACKED ST/RGBAQ/XYZ*): [(X, Y, Z, s, t, q, rgba), ...] per vertex,
    and index triples. Sprites, lines and points are left out (HUD and effects)."""
    verts, tris = [], []; off = 0; prim = 0
    while off + 4 <= len(g):
        size, = struct.unpack_from('<I', g, off); off += 4; pk = g[off:off + size]; off += size; p = 0
        while p + 16 <= len(pk):
            lo, hi = struct.unpack_from('<QQ', pk, p); p += 16
            nloop = lo & 0x7fff; eop = (lo >> 15) & 1; flg = (lo >> 58) & 3; nreg = (lo >> 60) & 15 or 16
            if (lo >> 46) & 1: prim = (lo >> 47) & 7
            regs = [(hi >> (4 * i)) & 15 for i in range(nreg)]
            if flg != 0:
                p += ((nloop * nreg + 1) // 2) * 16 if flg == 1 else nloop * 16
                if eop: break
                continue
            queue = []; st = (0.0, 0.0, 1.0); rgba = (128, 128, 128, 128)
            for _ in range(nloop):
                for r in regs:
                    q = pk[p:p + 16]; p += 16
                    if r == 2: st = struct.unpack_from('<3f', q)
                    elif r == 1: rgba = struct.unpack_from('<4I', q)
                    elif r == 0xe:
                        data, addr = struct.unpack_from('<QQ', q)
                        if addr & 0xff == 0: prim = data & 7
                    elif r in (4, 5, 0xc, 0xd):
                        x, y, z, w = struct.unpack_from('<4I', q)
                        kick = r in (4, 5) and not (w >> 15) & 1
                        z = (z >> 4) if r in (4, 0xc) else z   # XYZF: 24-bit Z in bits 4-27
                        verts.append((x & 0xffff, y & 0xffff, z, st[0], st[1], st[2], rgba)); i = len(verts) - 1
                        queue.append(i)
                        if not kick: continue
                        if prim == 3 and len(queue) >= 3 and len(queue) % 3 == 0: tris.append(tuple(queue[-3:]))
                        elif prim == 4 and len(queue) >= 3: tris.append(tuple(queue[-3:]))
                        elif prim == 5 and len(queue) >= 3: tris.append((queue[0], queue[-2], queue[-1]))
            if eop: break
    return verts, tris

def runs(prefix):
    """(code, data, state, tick) per run: from <prefix>.bundle (F11 capture) or <prefix>.N.code/.data/.state/.tick."""
    import os
    if os.path.exists(prefix + '.bundle'):
        b = open(prefix + '.bundle', 'rb').read(); o = 0; code = b''
        while o + 32 <= len(b) and b[o:o + 4] == b'VUR1':
            tick, = struct.unpack_from('<Q', b, o + 8); withCode = b[o + 17]
            cs, ds, ss = struct.unpack_from('<3I', b, o + 20); o += 32
            if withCode: code = b[o:o + cs]; o += cs
            data = b[o:o + ds]; o += ds; state = b[o:o + ss]; o += ss
            if len(state) < ss: break  # a run cut short when the game closed
            yield code, data, state, tick
        return
    for code_file in sorted(glob.glob(prefix + '.*.code'), key=lambda f: int(f.rsplit('.', 2)[1])):
        stem = code_file[:-5]
        try: tick = struct.unpack('<Q', open(stem + '.tick', 'rb').read())[0]
        except OSError: tick = 0
        yield open(code_file, 'rb').read(), open(stem + '.data', 'rb').read(), open(stem + '.state', 'rb').read(), tick

def unproject(v, cam):
    """A vertex as the GS got it (12.4 screen X, Y, Z) back to view space, with the frame's projection."""
    fx, fy, cx, cy, za, zb = cam
    X, Y, Z = v[0] / 16.0, v[1] / 16.0, float(v[2])
    if Z - za <= 0: return None
    w = zb / (Z - za)
    return np.array([(X - cx) / fx * w, (Y - cy) / fy * w, w])

def gif_mesh(g, cam):
    verts, tris = gif_triangles(g)
    pos = [unproject(v, cam) for v in verts]
    keep = [t for t in tris if all(pos[i] is not None for i in t)]
    P, N, T, C, I = [], [], [], [], []
    for t in keep:
        a, b, c = (pos[i] for i in t)
        n = np.cross(b - a, c - a); n = n / (np.linalg.norm(n) or 1)
        for i in t:
            v = verts[i]; q = v[5] or 1.0
            P.append(pos[i]); N.append(n); T.append(np.array([v[3] / q, v[4] / q]))
            C.append(np.clip(np.array(v[6][:3], float) / 128.0, 0, 1))
        I.append((len(P) - 3, len(P) - 2, len(P) - 1))
    return P, N, T, C, I

def main(prefix, out, gifprefix=None):
    groups = {'characters': [], 'scenery': [], 'world': []}
    cams = []; ticks = {}; others = []
    for index, (code, d, st, tick) in enumerate(runs(prefix)):
        isDa28 = fnv(code[DA28[0]:DA28[1]]) == DA28[2]
        isActor = fnv(code[ACTOR[0]:ACTOR[1]]) == ACTOR[2]
        vf = np.array(struct.unpack_from('<128f', st, 0)).reshape(32, 4)
        off = (512 + 64 + 16 + 16 + 16 + 8 + 6 + 3) // 4 * 4; top, = struct.unpack_from('<I', st, off)
        pc, = struct.unpack_from('<I', st, 512 + 64 + 16 + 16)
        ticks[tick] = ticks.get(tick, 0) + 1
        if isDa28 and pc == DA28[0]: m = run_mesh(d, top, vf); kind = 'characters'
        elif isActor and pc == ACTOR[0]: m = actor_mesh(d, top, vf); kind = 'scenery'
        else:
            others.append(index); continue
        cams += m[5]
        if m[4]: groups[kind].append(m[:5])
    if not cams:
        sys.exit('no character or scenery runs found: the projection is unknown')
    cam = tuple(np.median(np.array(cams), axis=0))
    if gifprefix:
        for index in others:
            try: g = open(f'{gifprefix}.{index}.gif', 'rb').read()
            except OSError: continue
            m = gif_mesh(g, cam)
            if m[4]: groups['world'].append(m)
    # glTF: x right, y up, -z forward; the PS2's view space: x right, y down, +z (w) forward.
    flip = np.array([1.0, -1.0, -1.0])
    blobs, views, accessors, meshes, nodes = [], [], [], [], []
    def add(arr, typ, comp, minmax=False):
        b = arr.tobytes(); off = sum(len(x) for x in blobs); blobs.append(b)
        views.append({'buffer': 0, 'byteOffset': off, 'byteLength': len(b)})
        a = {'bufferView': len(views) - 1, 'componentType': comp, 'count': len(arr), 'type': typ}
        if minmax: a['min'] = arr.min(0).tolist(); a['max'] = arr.max(0).tolist()
        accessors.append(a); return len(accessors) - 1
    summary = []
    for name, ms in groups.items():
        P, N, T, C, I = [], [], [], [], []
        for pos, nrm, uv, col, tris in ms:
            base = len(P)
            P += [p * flip for p in pos]; N += [n * flip for n in nrm]; T += list(uv); C += list(col)
            I += [(a + base, c + base, b + base) for a, b, c in tris]  # the flip mirrors: swap two to keep facing
        if not I: continue
        P = np.array(P, np.float32); N = np.array(N, np.float32); T = np.array(T, np.float32)
        C = np.array(C, np.float32); I = np.array(I, np.uint32).ravel()
        prim = {'attributes': {'POSITION': add(P, 'VEC3', 5126, True), 'NORMAL': add(N, 'VEC3', 5126),
                               'TEXCOORD_0': add(T, 'VEC2', 5126), 'COLOR_0': add(C, 'VEC3', 5126)},
                'indices': add(I, 'SCALAR', 5125), 'material': 0}
        meshes.append({'name': name, 'primitives': [prim]}); nodes.append({'mesh': len(meshes) - 1, 'name': name})
        summary.append(f'{name}: {len(ms)} batches, {len(I) // 3} triangles')
    nodes.append({'name': 'game camera', 'camera': 0})
    buf = b''.join(blobs)
    doc = {'asset': {'version': '2.0', 'generator': 'dw5xl issue 101 scene_export'},
           'buffers': [{'byteLength': len(buf)}], 'bufferViews': views, 'accessors': accessors,
           'materials': [{'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0,
                                                   'roughnessFactor': 1}, 'doubleSided': True}],
           'meshes': meshes, 'nodes': nodes,
           'cameras': [{'type': 'perspective', 'perspective': {'yfov': float(2 * np.arctan(224 / cam[1])),
                                                              'aspectRatio': 16 / 9, 'znear': 1.0, 'zfar': 200000.0}}],
           'scenes': [{'nodes': list(range(len(nodes)))}], 'scene': 0}
    if out.endswith('.glb'):
        js = json.dumps(doc).encode(); js += b' ' * ((4 - len(js) % 4) % 4); buf += b'\0' * ((4 - len(buf) % 4) % 4)
        open(out, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(buf)) +
                              struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(buf), 0x004E4942) + buf)
    else:
        doc['buffers'][0]['uri'] = 'data:application/octet-stream;base64,' + base64.b64encode(buf).decode()
        json.dump(doc, open(out, 'w'))
    print('; '.join(summary) + f'; runs per field {ticks}; projection fx {cam[0]:.1f} fy {cam[1]:.1f} '
          f'centre {cam[2]:.1f},{cam[3]:.1f} z {cam[4]:.1f} + {cam[5]:.0f}/w')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
