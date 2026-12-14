#!/usr/bin/env python3
"""Issue 101 phase 0: one battle frame's characters, soldiers and officers (the da28 and battle actor VU1 program
families) as a glTF scene in the camera's view space, from VU1 run captures (PS2X_VU1_RUN_CAPTURE=<prefix>,
_FROM=key, F11).
usage: scene_export.py <capture prefix> <out.gltf>   (reads <prefix>.N.code/.data/.state/.tick)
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
    return SR, t, (fx, fy, cx, cy)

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

def main(prefix, out):
    meshes = []; cams = []; ticks = {}
    for code, d, st, tick in runs(prefix):
        isDa28 = fnv(code[DA28[0]:DA28[1]]) == DA28[2]
        isActor = fnv(code[ACTOR[0]:ACTOR[1]]) == ACTOR[2]
        if not (isDa28 or isActor): continue
        vf = np.array(struct.unpack_from('<128f', st, 0)).reshape(32, 4)
        off = (512 + 64 + 16 + 16 + 16 + 8 + 6 + 3) // 4 * 4; top, = struct.unpack_from('<I', st, off)
        pc, = struct.unpack_from('<I', st, 512 + 64 + 16 + 16)
        if isDa28 and pc == DA28[0]: m = run_mesh(d, top, vf)
        elif isActor and pc == ACTOR[0]: m = actor_mesh(d, top, vf)
        else: continue
        if m[4]: meshes.append(m + (tick,)); ticks[tick] = ticks.get(tick, 0) + 1
    if not meshes:
        sys.exit('no character runs found')
    # One field: the most common tick (runs of a neighbouring field would show a second, moved copy).
    keep = max(ticks, key=ticks.get)
    meshes = [m for m in meshes if m[6] == keep]
    cams = np.array([c for m in meshes for c in m[5]])
    # glTF: x right, y up, -z forward; the PS2's view space: x right, y down, +z (w) forward.
    flip = np.array([1.0, -1.0, -1.0])
    P, N, T, C, I = [], [], [], [], []
    for pos, nrm, uv, col, tris, _, _ in meshes:
        base = len(P)
        P += [p * flip for p in pos]; N += [n * flip for n in nrm]; T += uv; C += col
        I += [(a + base, c + base, b + base) for a, b, c in tris]  # flipping y and z keeps the winding: swap two
    P = np.array(P, np.float32); N = np.array(N, np.float32); T = np.array(T, np.float32)
    C = np.array(C, np.float32); I = np.array(I, np.uint32).ravel()
    blobs = [P.tobytes(), N.tobytes(), T.tobytes(), C.tobytes(), I.tobytes()]
    buf = b''.join(blobs); views = []; o = 0
    for b in blobs:
        views.append({'buffer': 0, 'byteOffset': o, 'byteLength': len(b)}); o += len(b)
    acc = [
        {'bufferView': 0, 'componentType': 5126, 'count': len(P), 'type': 'VEC3', 'min': P.min(0).tolist(), 'max': P.max(0).tolist()},
        {'bufferView': 1, 'componentType': 5126, 'count': len(N), 'type': 'VEC3'},
        {'bufferView': 2, 'componentType': 5126, 'count': len(T), 'type': 'VEC2'},
        {'bufferView': 3, 'componentType': 5126, 'count': len(C), 'type': 'VEC3'},
        {'bufferView': 4, 'componentType': 5125, 'count': len(I), 'type': 'SCALAR'}]
    doc = {'asset': {'version': '2.0', 'generator': 'dw5xl issue 101 scene_export'},
           'buffers': [{'byteLength': len(buf), 'uri': 'data:application/octet-stream;base64,' + base64.b64encode(buf).decode()}],
           'bufferViews': views, 'accessors': acc,
           'materials': [{'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0, 'roughnessFactor': 1}, 'doubleSided': True}],
           'meshes': [{'name': 'characters', 'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2, 'COLOR_0': 3}, 'indices': 4, 'material': 0}]}],
           'nodes': [{'mesh': 0, 'name': 'characters (view space)'},
                     {'name': 'camera', 'camera': 0}],
           'cameras': [{'type': 'perspective', 'perspective': {'yfov': float(2 * np.arctan(224 / np.median(cams[:, 1]))), 'aspectRatio': 16 / 9, 'znear': 1.0, 'zfar': 100000.0}}],
           'scenes': [{'nodes': [0, 1]}], 'scene': 0}
    json.dump(doc, open(out, 'w'))
    print(f'{len(meshes)} batches from field {keep}, {len(P)} vertices, {len(I)//3} triangles; runs per field {ticks}; '
          f'projection fx {np.median(cams[:,0]):.1f} fy {np.median(cams[:,1]):.1f} centre {np.median(cams[:,2]):.1f},{np.median(cams[:,3]):.1f}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
