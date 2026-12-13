#!/usr/bin/env python3
"""Check PC SETTINGS' UPSCALER shader (nis_present.h) against NVIDIA's own NIS compute shader.

  tools/debug/nis_check.py <NVIDIAImageScaling/NIS folder> <image>...

Runs NVIDIA Image Scaling's NVScaler (NIS_Scaler.h, full precision) and our fragment-shader port on each image at
1.5x, 2x and 2.4x with sharpness 0, 0.5 and 1, and prints the largest difference (in 1/255). Both read texels exactly
(nearest), so a correct port matches to rounding (the commit that added the port measured < 0.0001/255). Needs a
desktop OpenGL 4.5 context through EGL (moderngl; a software driver such as llvmpipe is fine), numpy and OpenCV.
The NIS SDK (MIT) is NVIDIA's: github.com/NVIDIAGameWorks/NVIDIAImageScaling, not part of this repository.
"""
import pathlib, sys, re, struct, numpy as np, moderngl, cv2
if len(sys.argv) < 3:
    sys.exit(__doc__)
nis_dir, images = sys.argv[1], sys.argv[2:]
header = pathlib.Path(__file__).resolve().parents[2] / 'external/PS2Recomp/ps2xRuntime/src/lib/nis_present.h'
port_text = ''.join(re.findall(r'R"NIS\((.*?)\)NIS"', header.read_text(), re.S))
ctx = moderngl.create_standalone_context(backend='egl', require=450)

scaler = open(nis_dir + '/NIS_Scaler.h').read()
scaler = scaler.replace('sampler2D(x, samplerLinearClamp)', 'x').replace('sampler2D(x, sampler)', 'x')
cfg = open(nis_dir + '/NIS_Config.h').read()
def table(name):
    m = re.search(r'constexpr float ' + name + r'\[kPhaseCount\]\[kFilterSize\] = \{(.*?)\};', cfg, re.S)
    rows = re.findall(r'\{([^{}]*)\}', m.group(1))
    return np.array([[float(x.strip().rstrip('f')) for x in r.split(',') if x.strip()] for r in rows], np.float32)
coef_scale, coef_usm = table('coef_scale'), table('coef_usm')

ref_src = '''#version 450
#define NIS_GLSL 1
#define NIS_SCALER 1
#define NIS_USE_HALF_PRECISION 0
#define NIS_BLOCK_WIDTH 32
#define NIS_BLOCK_HEIGHT 24
#define NIS_THREAD_GROUP_SIZE 256
layout(std140, binding=0) uniform const_buffer {
 float kDetectRatio; float kDetectThres; float kMinContrastRatio; float kRatioNorm;
 float kContrastBoost; float kEps; float kSharpStartY; float kSharpScaleY;
 float kSharpStrengthMin; float kSharpStrengthScale; float kSharpLimitMin; float kSharpLimitScale;
 float kScaleX; float kScaleY; float kDstNormX; float kDstNormY; float kSrcNormX; float kSrcNormY;
 uint kInputViewportOriginX; uint kInputViewportOriginY; uint kInputViewportWidth; uint kInputViewportHeight;
 uint kOutputViewportOriginX; uint kOutputViewportOriginY; uint kOutputViewportWidth; uint kOutputViewportHeight;
 float reserved0; float reserved1; };
layout(binding=2) uniform sampler2D in_texture;
layout(binding=3, rgba32f) uniform writeonly image2D out_texture;
layout(binding=4) uniform sampler2D coef_scaler;
layout(binding=5) uniform sampler2D coef_usm;
''' + scaler + '''
layout(local_size_x=NIS_THREAD_GROUP_SIZE) in;
void main() { NVScaler(gl_WorkGroupID.xy, gl_LocalInvocationID.x); }
'''
ref = ctx.compute_shader(ref_src)

def config(sharp, iw, ih, ow, oh):
    s = min(max(sharp, 0.0), 1.0) - 0.5
    MaxS = 1.25 if s >= 0 else 1.75; MinS = 1.25 if s >= 0 else 1.0; LimS = 1.25 if s >= 0 else 1.0
    smin = max(0.0, 0.4 + s * MinS * 1.2); smax = 1.6 + s * MaxS * 1.8
    lmin = max(0.1, 0.14 + s * LimS * 0.32); lmax = 0.5 + s * LimS * 0.6
    return dict(kDetectRatio=2 * 1127.0 / 1024.0, kDetectThres=64.0 / 1024.0, kMinContrastRatio=2.0,
                kRatioNorm=1.0 / (10.0 - 2.0), kContrastBoost=1.0, kEps=1.0 / 255.0, kSharpStartY=0.45,
                kSharpScaleY=1.0 / (0.9 - 0.45), kSharpStrengthMin=smin, kSharpStrengthScale=smax - smin,
                kSharpLimitMin=lmin, kSharpLimitScale=lmax - lmin)

def coef_tex(t):
    a = np.zeros((64, 8), np.float32); a[:, :6] = t[:, :6]
    tx = ctx.texture((2, 64), 4, a.tobytes(), dtype='f4'); tx.filter = (moderngl.NEAREST, moderngl.NEAREST); return tx

port_src = port_text
vs = '''#version 330
in vec2 pos; out vec2 fragTexCoord; out vec4 fragColor;
void main(){ fragTexCoord = pos * 0.5 + 0.5; fragColor = vec4(1.0); gl_Position = vec4(pos, 0.0, 1.0); }'''
port = ctx.program(vertex_shader=vs, fragment_shader=port_src)
quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
vao = ctx.vertex_array(port, [(quad, '2f', 'pos')])

worst = 0.0
for path in images:
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    ih, iw = img.shape[:2]
    rgba = np.dstack([img, np.full((ih, iw), 255, np.uint8)])
    src = ctx.texture((iw, ih), 4, rgba.tobytes()); src.filter = (moderngl.NEAREST, moderngl.NEAREST); src.repeat_x = src.repeat_y = False
    for scale in (1.5, 2.0, 2.4):
        for sharp in (0.0, 0.5, 1.0):
            ow, oh = int(round(iw * scale)), int(round(ih * scale))
            c = config(sharp, iw, ih, ow, oh)
            ub = struct.pack('12f6f8I2f', *[c[k] for k in ('kDetectRatio', 'kDetectThres', 'kMinContrastRatio', 'kRatioNorm',
                 'kContrastBoost', 'kEps', 'kSharpStartY', 'kSharpScaleY', 'kSharpStrengthMin', 'kSharpStrengthScale',
                 'kSharpLimitMin', 'kSharpLimitScale')], iw / ow, ih / oh, 1 / ow, 1 / oh, 1 / iw, 1 / ih,
                 0, 0, iw, ih, 0, 0, ow, oh, 0.0, 0.0)
            buf = ctx.buffer(ub); buf.bind_to_uniform_block(0)
            out = ctx.texture((ow, oh), 4, dtype='f4')
            src.use(2); out.bind_to_image(3, read=False, write=True)
            cs, cu = coef_tex(coef_scale), coef_tex(coef_usm); cs.use(4); cu.use(5)
            ref.run((ow + 31) // 32, (oh + 23) // 24, 1)
            ctx.finish()
            a = np.clip(np.frombuffer(out.read(), np.float32).reshape(oh, ow, 4)[..., :3], 0, 1)
            # the port: one fragment per output pixel
            fbo = ctx.framebuffer([ctx.texture((ow, oh), 4, dtype='f4')])
            fbo.use(); ctx.viewport = (0, 0, ow, oh)
            src.use(0); port['texture0'] = 0
            port['srcSize'] = (iw, ih)
            if 'dstSizeT' in port: port['dstSizeT'] = (ow, oh)
            if 'texSize' in port: port['texSize'] = (iw, ih)
            if 'fragToSrc' in port: port['fragToSrc'] = (iw / ow, 0.0, ih / oh, 0.0)
            for k, v in c.items():
                if k in port: port[k] = v
            vao.render(moderngl.TRIANGLE_STRIP)
            ctx.finish()
            b = np.frombuffer(fbo.color_attachments[0].read(), np.float32).reshape(oh, ow, 4)[..., :3]
            d = np.abs(a - b) * 255
            worst = max(worst, d.max())
            print(f'{path.split("/")[-1]} {iw}x{ih} x{scale} sharp {sharp}: max diff {d.max():.4f} /255, mean {d.mean():.5f}, '
                  f'pixels off by >0.5: {(d.max(axis=2) > 0.5).mean() * 100:.3f}%')
print(f'largest difference: {worst:.6f}/255')
sys.exit(0 if worst < 0.01 else 1)
