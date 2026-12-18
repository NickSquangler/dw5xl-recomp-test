// DW5XL fork, issue 144 step 2: photo sky preparation (see sky_prep.h).
#include "sky_prep.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace skyprep
{
namespace
{
constexpr float kPi = 3.14159265358979f;
constexpr float kDeg = kPi / 180.0f;
constexpr int kRings = 180;                      // removeSun's glow profile: 0.5-degree rings out to 90
constexpr float kRingDeg = 0.5f, kGlowMaxDeg = 90.0f, kHaloRefDeg = 40.0f;

float dot(Dir a, Dir b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Dir normalize(Dir d)
{
    const float l = std::sqrt(dot(d, d));
    return l > 0.0f ? Dir{d.x / l, d.y / l, d.z / l} : Dir{0.0f, 1.0f, 0.0f};
}
Dir cross(Dir a, Dir b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float smoothstep(float a, float b, float x)
{
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
float rowElevation(const Panorama &p, float y) { return p.topDeg - (y + 0.5f) / float(p.h) * (p.topDeg - p.bottomDeg); }

// Calls fn(x, y, angleDeg) for every pixel within radiusDeg of d.
template <typename Fn> void forEachNear(const Panorama &p, Dir d, float radiusDeg, Fn fn)
{
    float az, el;
    toAngles(d, az, el);
    const float span = p.topDeg - p.bottomDeg;
    const int y0 = std::max(0, int(std::floor((p.topDeg - (el + radiusDeg)) / span * float(p.h))) - 1);
    const int y1 = std::min(p.h - 1, int(std::ceil((p.topDeg - (el - radiusDeg)) / span * float(p.h))) + 1);
    const float cosMin = std::cos(radiusDeg * kDeg);
    const float centreX = az / 360.0f * float(p.w) - 0.5f;
    for (int y = y0; y <= y1; ++y)
    {
        const float rowEl = rowElevation(p, float(y));
        const float c = std::cos(rowEl * kDeg);
        int half = p.w / 2 + 1;
        if (std::fabs(rowEl) + radiusDeg < 89.0f && c > 1e-3f)
            half = std::min(half, int(std::ceil(radiusDeg / c * 1.05f / 360.0f * float(p.w))) + 2);
        for (int k = -half; k <= half; ++k)
        {
            int x = int(std::lround(centreX)) + k;
            x = ((x % p.w) + p.w) % p.w;
            if (half == p.w / 2 + 1 && k == half && p.w % 2 == 0) continue;   // the full row: each column once
            const Dir q = direction(p, float(x), float(y));
            const float cd = dot(q, d);
            if (cd < cosMin) continue;
            fn(x, y, std::acos(std::min(cd, 1.0f)) / kDeg);
        }
    }
}

float median(std::vector<float> &v, float q)
{
    if (v.empty()) return 0.0f;
    const size_t i = std::min(v.size() - 1, size_t(q * float(v.size() - 1) + 0.5f));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(i), v.end());
    return v[i];
}

void put32(std::ofstream &o, uint32_t v) { o.write(reinterpret_cast<const char *>(&v), 4); }
void putF(std::ofstream &o, float v) { o.write(reinterpret_cast<const char *>(&v), 4); }
bool get32(std::ifstream &i, uint32_t &v) { return bool(i.read(reinterpret_cast<char *>(&v), 4)); }
bool getF(std::ifstream &i, float &v) { return bool(i.read(reinterpret_cast<char *>(&v), 4)); }
} // namespace

Dir direction(const Panorama &p, float x, float y)
{
    const float phi = 2.0f * kPi * (x + 0.5f) / float(p.w);
    const float el = rowElevation(p, y) * kDeg;
    return {std::cos(el) * std::sin(phi), std::sin(el), std::cos(el) * std::cos(phi)};
}

Dir fromAngles(float azimuthDeg, float elevationDeg)
{
    const float phi = azimuthDeg * kDeg, el = elevationDeg * kDeg;
    return {std::cos(el) * std::sin(phi), std::sin(el), std::cos(el) * std::cos(phi)};
}

void toAngles(Dir d, float &azimuthDeg, float &elevationDeg)
{
    d = normalize(d);
    float phi = std::atan2(d.x, d.z);
    if (phi < 0.0f) phi += 2.0f * kPi;
    azimuthDeg = phi / kDeg;
    elevationDeg = std::asin(std::clamp(d.y, -1.0f, 1.0f)) / kDeg;
}

float angleDeg(Dir a, Dir b) { return std::acos(std::clamp(dot(normalize(a), normalize(b)), -1.0f, 1.0f)) / kDeg; }

Sun findSun(const Panorama &p)
{
    Sun sun;
    if (p.w <= 0 || p.h <= 0) return sun;
    // the brightest 16 x 16 block above -2 degrees (box filtered: a single star cannot win against the sun or the moon)
    const int B = 16, bw = (p.w + B - 1) / B, bh = (p.h + B - 1) / B;
    float best = -1.0f;
    int bx = 0, by = 0;
    for (int j = 0; j < bh; ++j)
    {
        if (rowElevation(p, float(std::min(p.h - 1, j * B + B / 2))) < -2.0f) continue;
        for (int i = 0; i < bw; ++i)
        {
            double sum = 0.0;
            int n = 0;
            for (int y = j * B; y < std::min(p.h, j * B + B); ++y)
                for (int x = i * B; x < std::min(p.w, i * B + B); ++x) { sum += luminance(p.at(x, y)); ++n; }
            const float m = n ? float(sum / n) : 0.0f;
            if (m > best) { best = m; bx = i; by = j; }
        }
    }
    // the brightest pixel in that block, then the centroid of the bright pixels within 2 degrees of it
    int px = bx * B, py = by * B;
    float peak = -1.0f;
    for (int y = by * B; y < std::min(p.h, by * B + B); ++y)
        for (int x = bx * B; x < std::min(p.w, bx * B + B); ++x)
            if (luminance(p.at(x, y)) > peak) { peak = luminance(p.at(x, y)); px = x; py = y; }
    Dir d = direction(p, float(px), float(py));
    for (int pass = 0; pass < 2; ++pass)
    {
        float localPeak = 0.0f;
        forEachNear(p, d, 2.0f, [&](int x, int y, float) { localPeak = std::max(localPeak, luminance(p.at(x, y))); });
        Dir c{0.0f, 0.0f, 0.0f};
        forEachNear(p, d, 2.0f, [&](int x, int y, float) {
            const float l = luminance(p.at(x, y));
            if (l < 0.5f * localPeak) return;
            const Dir q = direction(p, float(x), float(y));
            c.x += q.x * l; c.y += q.y * l; c.z += q.z * l;
        });
        d = normalize(c);
        peak = localPeak;
    }
    float az, el;
    toAngles(d, az, el);
    return measureSun(p, az, el);
}

Sun measureSun(const Panorama &p, float azimuthDeg, float elevationDeg)
{
    Sun sun;
    sun.azimuthDeg = azimuthDeg; sun.elevationDeg = elevationDeg;
    const Dir d = fromAngles(azimuthDeg, elevationDeg);
    float peak = 0.0f;
    forEachNear(p, d, 2.0f, [&](int x, int y, float) { peak = std::max(peak, luminance(p.at(x, y))); });
    sun.peak = peak;
    // background and glow: ring averages every 0.25 degrees out to 25
    constexpr int kBins = 100;
    std::vector<double> sum(kBins, 0.0);
    std::vector<int> count(kBins, 0);
    std::vector<float> far;
    forEachNear(p, d, 25.0f, [&](int x, int y, float a) {
        const float l = luminance(p.at(x, y));
        const int b = std::min(kBins - 1, int(a / 0.25f));
        sum[size_t(b)] += l; ++count[size_t(b)];
        if (a >= 15.0f) far.push_back(l);
    });
    sun.background = median(far, 0.5f);
    sun.glowRadiusDeg = 12.0f;
    for (int b = 2; b < kBins; ++b)
        if (count[size_t(b)] > 0 && float(sum[size_t(b)] / count[size_t(b)]) <= 1.25f * sun.background)
        {
            sun.glowRadiusDeg = std::min(12.0f, (float(b) + 0.5f) * 0.25f);
            break;
        }
    sun.fillRadiusDeg = std::clamp(sun.glowRadiusDeg * 1.25f, 2.0f, 15.0f);
    sun.found = peak > 0.0f;
    return sun;
}

namespace
{
// Fills every pixel within r of s from 256 averages of the ring just outside (inverse-square weights), blended back
// into the picture over the outer 20 % of the radius.
void fillCore(Panorama &p, Dir s, Dir e1, Dir e2, float r)
{
    constexpr int K = 256;
    struct Bin { double c[3] = {0, 0, 0}; Dir d{0, 0, 0}; int n = 0; };
    std::vector<Bin> bins(K);
    forEachNear(p, s, r + 1.0f, [&](int x, int y, float a) {
        if (a < r) return;
        const Dir q = direction(p, float(x), float(y));
        float t = std::atan2(dot(q, e2), dot(q, e1));
        if (t < 0.0f) t += 2.0f * kPi;
        Bin &b = bins[size_t(std::min(K - 1, int(t / (2.0f * kPi) * float(K))))];
        const float *c = p.at(x, y);
        for (int k = 0; k < 3; ++k) b.c[k] += c[k];
        b.d.x += q.x; b.d.y += q.y; b.d.z += q.z;
        ++b.n;
    });
    struct Sample { float c[3]; Dir d; };
    std::vector<Sample> ring;
    for (const Bin &b : bins)
        if (b.n > 0)
            ring.push_back({{float(b.c[0] / b.n), float(b.c[1] / b.n), float(b.c[2] / b.n)}, normalize(b.d)});
    if (ring.empty()) return;
    forEachNear(p, s, r, [&](int x, int y, float a) {
        const Dir q = direction(p, float(x), float(y));
        double acc[3] = {0, 0, 0}, wsum = 0.0;
        for (const Sample &smp : ring)
        {
            const float d2 = 2.0f * (1.0f - dot(q, smp.d));   // ~ squared angle
            const double w = 1.0 / (double(d2) + 1e-7);
            for (int k = 0; k < 3; ++k) acc[k] += w * smp.c[k];
            wsum += w;
        }
        float *c = p.at(x, y);
        const float t = smoothstep(0.8f * r, r, a);
        for (int k = 0; k < 3; ++k) c[k] = float(acc[k] / wsum) * (1.0f - t) + c[k] * t;
    });
}
} // namespace

void removeSun(Panorama &p, Sun &sun)
{
    if (!sun.found) return;
    const Dir s = fromAngles(sun.azimuthDeg, sun.elevationDeg);
    const Dir e1 = std::fabs(s.y) > 0.99f ? Dir{1.0f, 0.0f, 0.0f} : normalize(cross(Dir{0.0f, 1.0f, 0.0f}, s));
    const Dir e2 = cross(s, e1);
    // 1. The sky without the sun: per row, the median of each colour channel over the pixels more than 60 degrees from
    //    it (the sky's own change with height, the horizon's haze included), smoothed over 5 rows.
    std::vector<float> base(size_t(p.h) * 3u, -1.0f);
    {
        std::vector<float> ch[3];
        for (int y = 0; y < p.h; ++y)
        {
            for (auto &v : ch) v.clear();
            for (int x = 0; x < p.w; ++x)
            {
                if (dot(direction(p, float(x), float(y)), s) > 0.5f) continue;   // within 60 degrees
                const float *c = p.at(x, y);
                for (int k = 0; k < 3; ++k) ch[k].push_back(c[k]);
            }
            if (ch[0].size() >= 16)
                for (int k = 0; k < 3; ++k) base[size_t(y) * 3u + size_t(k)] = std::max(median(ch[k], 0.5f), 1e-6f);
        }
        for (int pass = 0; pass < 2; ++pass)   // rows without such pixels (near a pole) take the nearest row's
        {
            float last[3] = {-1.0f, -1.0f, -1.0f};
            for (int n = 0; n < p.h; ++n)
            {
                const int y = pass == 0 ? n : p.h - 1 - n;
                float *b = &base[size_t(y) * 3u];
                if (b[0] < 0.0f && last[0] >= 0.0f) std::memcpy(b, last, sizeof(last));
                else if (b[0] >= 0.0f) std::memcpy(last, b, sizeof(last));
            }
        }
        std::vector<float> t = base;
        for (int y = 0; y < p.h; ++y)
            for (int k = 0; k < 3; ++k)
            {
                double acc = 0.0;
                int n = 0;
                for (int d = -2; d <= 2; ++d)
                    if (y + d >= 0 && y + d < p.h && t[size_t(y + d) * 3u + size_t(k)] > 0.0f) { acc += t[size_t(y + d) * 3u + size_t(k)]; ++n; }
                base[size_t(y) * 3u + size_t(k)] = n ? float(acc / n) : 1.0f;
            }
    }
    // 2. The glow: per 0.5-degree ring around the sun, the median of each channel over the sky's own level (> 1 where the
    //    glow adds light), smoothed over 3 rings and made to fall outwards; it ends where the luminance ratio is <= 1.02.
    std::vector<std::vector<float>> ratios(size_t(kRings) * 3u);
    forEachNear(p, s, kGlowMaxDeg, [&](int x, int y, float a) {
        const int ring = std::min(kRings - 1, int(a / kRingDeg));
        const float *c = p.at(x, y), *b = &base[size_t(y) * 3u];
        for (int k = 0; k < 3; ++k) ratios[size_t(ring) * 3u + size_t(k)].push_back(c[k] / b[k]);
    });
    std::vector<float> R(size_t(kRings) * 3u, 1.0f);
    for (int r = 0; r < kRings; ++r)
        for (int k = 0; k < 3; ++k)
        {
            std::vector<float> &v = ratios[size_t(r) * 3u + size_t(k)];
            R[size_t(r) * 3u + size_t(k)] = v.empty() ? (r > 0 ? R[size_t(r - 1) * 3u + size_t(k)] : 1.0f) : median(v, 0.5f);
        }
    {
        std::vector<float> t = R;
        for (int r = 0; r < kRings; ++r)
            for (int k = 0; k < 3; ++k)
            {
                double acc = 0.0;
                int n = 0;
                for (int d = -1; d <= 1; ++d)
                    if (r + d >= 0 && r + d < kRings) { acc += t[size_t(r + d) * 3u + size_t(k)]; ++n; }
                R[size_t(r) * 3u + size_t(k)] = float(acc / n);
            }
        for (int r = 1; r < kRings; ++r)
            for (int k = 0; k < 3; ++k)
                R[size_t(r) * 3u + size_t(k)] = std::min(R[size_t(r) * 3u + size_t(k)], R[size_t(r - 1) * 3u + size_t(k)]);
    }
    // the broad brightening of the sun's half of the sky stays (it will face the game's sun): only the halo over the level
    // 40 degrees out is taken
    {
        const int ref = std::min(kRings - 1, int(kHaloRefDeg / kRingDeg));
        const float refR[3] = {R[size_t(ref) * 3u], R[size_t(ref) * 3u + 1u], R[size_t(ref) * 3u + 2u]};
        for (int r = 0; r < kRings; ++r)
            for (int k = 0; k < 3; ++k)
                R[size_t(r) * 3u + size_t(k)] = r >= ref ? 1.0f : std::max(1.0f, R[size_t(r) * 3u + size_t(k)] / std::max(refR[k], 1e-6f));
    }
    const auto lumRatio = [&](int r) { return luminance(&R[size_t(r) * 3u]); };
    int endRing = kRings - 1;
    for (int r = 0; r < kRings; ++r)
        if (lumRatio(r) <= 1.02f) { endRing = r; break; }
    const float endDeg = (float(endRing) + 0.5f) * kRingDeg;
    // 3. Dim it: each channel divided by the glow's ratio at the pixel's distance (never brightened; stars and clouds keep
    //    their own detail), easing to no change over the last 15 degrees before the end.
    forEachNear(p, s, endDeg, [&](int x, int y, float a) {
        const float fr = std::clamp(a / kRingDeg - 0.5f, 0.0f, float(kRings - 1));
        const int r0 = int(fr), r1 = std::min(kRings - 1, r0 + 1);
        const float t = fr - float(r0);
        const float keep = smoothstep(std::max(0.0f, endDeg - 15.0f), endDeg, a);
        float *c = p.at(x, y);
        for (int k = 0; k < 3; ++k)
        {
            const float ratio = std::max(1.0f, R[size_t(r0) * 3u + size_t(k)] * (1.0f - t) + R[size_t(r1) * 3u + size_t(k)] * t);
            c[k] *= (1.0f / ratio) * (1.0f - keep) + keep;
        }
    });
    // 4. The disc itself (the glow ratio above 3) is painted over from the ring just outside.
    float core = 1.0f;
    for (int r = 0; r < kRings; ++r)
        if (lumRatio(r) <= 3.0f) { core = (float(r) + 0.5f) * kRingDeg; break; }
    const float meanEnd = endDeg;
    sun.fillRadiusDeg = std::clamp(core * 1.3f, 1.0f, 10.0f);
    sun.glowRadiusDeg = meanEnd;
    fillCore(p, s, e1, e2, sun.fillRadiusDeg);
}

RemovalCheck checkRemoved(const Panorama &p, const Sun &sun)
{
    RemovalCheck rc;
    const Dir s = fromAngles(sun.azimuthDeg, sun.elevationDeg);
    std::vector<float> ring;
    forEachNear(p, s, 20.0f, [&](int x, int y, float a) {
        const float l = luminance(p.at(x, y));
        if (a <= 10.0f) rc.maxNear = std::max(rc.maxNear, l);
        else ring.push_back(l);
    });
    rc.ringP99 = median(ring, 0.99f);
    rc.pass = !ring.empty() && rc.maxNear <= 1.5f * rc.ringP99;
    return rc;
}

Panorama resample(const Panorama &in, int outW, float topDeg, float bottomDeg, bool mirror)
{
    const int f = std::max(1, in.w / std::max(1, outW));
    Panorama box;
    box.w = in.w / f; box.h = in.h / f; box.topDeg = in.topDeg; box.bottomDeg = in.bottomDeg;
    box.rgb.assign(size_t(box.w) * size_t(box.h) * 3u, 0.0f);
    for (int y = 0; y < box.h; ++y)
        for (int x = 0; x < box.w; ++x)
        {
            float acc[3] = {0, 0, 0};
            for (int j = 0; j < f; ++j)
                for (int i = 0; i < f; ++i)
                {
                    const float *c = in.at(x * f + i, y * f + j);
                    for (int k = 0; k < 3; ++k) acc[k] += c[k];
                }
            float *o = box.at(x, y);
            for (int k = 0; k < 3; ++k) o[k] = acc[k] / float(f * f);
        }
    Panorama out;
    out.w = box.w;
    out.h = std::max(1, int(std::lround(float(out.w) * (topDeg - bottomDeg) / 360.0f)));
    out.topDeg = topDeg; out.bottomDeg = bottomDeg;
    out.rgb.assign(size_t(out.w) * size_t(out.h) * 3u, 0.0f);
    for (int y = 0; y < out.h; ++y)
    {
        const float el = rowElevation(out, float(y));
        const float fy = std::clamp((box.topDeg - el) / (box.topDeg - box.bottomDeg) * float(box.h) - 0.5f, 0.0f, float(box.h - 1));
        const int y0 = int(fy), y1 = std::min(box.h - 1, y0 + 1);
        const float t = fy - float(y0);
        for (int x = 0; x < out.w; ++x)
        {
            const int sx = mirror ? out.w - 1 - x : x;
            const float *a = box.at(sx, y0), *b = box.at(sx, y1);
            float *o = out.at(x, y);
            for (int k = 0; k < 3; ++k) o[k] = a[k] + (b[k] - a[k]) * t;
        }
    }
    return out;
}

float horizonLuminance(const Panorama &p)
{
    double sum = 0.0;
    long n = 0;
    for (int y = 0; y < p.h; ++y)
    {
        const float el = rowElevation(p, float(y));
        if (el < 0.0f || el > 3.0f) continue;
        for (int x = 0; x < p.w; ++x) { sum += luminance(p.at(x, y)); ++n; }
    }
    return n ? float(sum / double(n)) : 0.0f;
}

uint32_t packRgb9e5(const float *rgb)
{
    constexpr int N = 9, Bias = 15, Emax = 31;
    const float maxVal = float(511) / 512.0f * std::ldexp(1.0f, Emax - Bias);
    float c[3];
    for (int k = 0; k < 3; ++k) c[k] = std::isfinite(rgb[k]) ? std::clamp(rgb[k], 0.0f, maxVal) : 0.0f;
    const float maxc = std::max({c[0], c[1], c[2]});
    if (maxc <= 0.0f) return 0u;
    int e = std::max(-Bias - 1, int(std::floor(std::log2(maxc)))) + 1 + Bias;
    float denom = std::ldexp(1.0f, e - Bias - N);
    if (int(std::floor(maxc / denom + 0.5f)) == (1 << N)) { denom *= 2.0f; ++e; }
    uint32_t m[3];
    for (int k = 0; k < 3; ++k) m[k] = uint32_t(std::min(511.0f, std::floor(c[k] / denom + 0.5f)));
    return m[0] | (m[1] << 9) | (m[2] << 18) | (uint32_t(e) << 27);
}

void unpackRgb9e5(uint32_t v, float *rgb)
{
    const float scale = std::ldexp(1.0f, int(v >> 27) - 15 - 9);
    rgb[0] = float(v & 511u) * scale;
    rgb[1] = float((v >> 9) & 511u) * scale;
    rgb[2] = float((v >> 18) & 511u) * scale;
}

bool writeSky(const std::string &path, const Panorama &p, const Sun &sun, bool mirrored, std::string &error, bool keepsSun)
{
    std::ofstream o(path, std::ios::binary);
    if (!o) { error = "cannot write " + path; return false; }
    o.write("DW5XLSKY", 8);
    put32(o, 1u); put32(o, uint32_t(p.w)); put32(o, uint32_t(p.h));
    putF(o, p.topDeg); putF(o, p.bottomDeg);
    putF(o, sun.azimuthDeg); putF(o, sun.elevationDeg); putF(o, sun.fillRadiusDeg);
    putF(o, horizonLuminance(p));
    put32(o, (mirrored ? 1u : 0u) | (keepsSun ? 2u : 0u));
    for (int k = 0; k < 5; ++k) put32(o, 0u);
    std::vector<uint32_t> row(size_t(p.w));
    for (int y = 0; y < p.h; ++y)
    {
        for (int x = 0; x < p.w; ++x) row[size_t(x)] = packRgb9e5(p.at(x, y));
        o.write(reinterpret_cast<const char *>(row.data()), std::streamsize(row.size() * 4u));
    }
    if (!o) { error = "write failed: " + path; return false; }
    return true;
}

bool readSky(const std::string &path, Panorama &p, Sun &sun, uint32_t &flags, std::string &error)
{
    std::ifstream i(path, std::ios::binary);
    char magic[8] = {};
    uint32_t version = 0, w = 0, h = 0, reserved = 0;
    float horizon = 0.0f;
    if (!i || !i.read(magic, 8) || std::memcmp(magic, "DW5XLSKY", 8) != 0) { error = "not a .dw5xlsky file: " + path; return false; }
    if (!get32(i, version) || version != 1u || !get32(i, w) || !get32(i, h) || w == 0 || h == 0 || w > 16384 || h > 16384 ||
        !getF(i, p.topDeg) || !getF(i, p.bottomDeg) || !getF(i, sun.azimuthDeg) || !getF(i, sun.elevationDeg) ||
        !getF(i, sun.fillRadiusDeg) || !getF(i, horizon) || !get32(i, flags))
    {
        error = "bad header: " + path;
        return false;
    }
    for (int k = 0; k < 5; ++k) get32(i, reserved);
    p.w = int(w); p.h = int(h);
    p.rgb.assign(size_t(w) * size_t(h) * 3u, 0.0f);
    std::vector<uint32_t> row(w);
    for (uint32_t y = 0; y < h; ++y)
    {
        if (!i.read(reinterpret_cast<char *>(row.data()), std::streamsize(w * 4u))) { error = "short file: " + path; return false; }
        for (uint32_t x = 0; x < w; ++x) unpackRgb9e5(row[x], p.at(int(x), int(y)));
    }
    sun.found = true;
    return true;
}

bool writePreview(const std::string &path, const Panorama &p, const Sun &sun, int width, std::string &error)
{
    const int W = std::max(16, std::min(width, p.w));
    const int H = std::max(1, int(std::lround(float(p.h) * float(W) / float(p.w))));
    const float k = 0.5f / std::max(horizonLuminance(p), 1e-6f);
    const int stride = (W * 3 + 3) & ~3;
    std::vector<uint8_t> px(size_t(stride) * size_t(H), 0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const float *c = p.at(std::min(p.w - 1, x * p.w / W), std::min(p.h - 1, y * p.h / H));
            uint8_t *o = &px[size_t(H - 1 - y) * size_t(stride) + size_t(x) * 3u];
            for (int ch = 0; ch < 3; ++ch)
            {
                const float v = k * c[ch];
                o[2 - ch] = uint8_t(std::lround(255.0f * std::pow(std::clamp(v / (1.0f + v), 0.0f, 1.0f), 1.0f / 2.2f)));
            }
        }
    if (sun.found && sun.elevationDeg <= p.topDeg && sun.elevationDeg >= p.bottomDeg)
    {
        const int sx = int(sun.azimuthDeg / 360.0f * float(W));
        const int sy = int((p.topDeg - sun.elevationDeg) / (p.topDeg - p.bottomDeg) * float(H));
        for (int d = -8; d <= 8; ++d)
            for (const auto &q : {std::make_pair(sx + d, sy), std::make_pair(sx, sy + d)})
            {
                const int x = ((q.first % W) + W) % W, y = q.second;
                if (y < 0 || y >= H) continue;
                uint8_t *o = &px[size_t(H - 1 - y) * size_t(stride) + size_t(x) * 3u];
                o[0] = 0; o[1] = 0; o[2] = 255;
            }
    }
    std::ofstream o(path, std::ios::binary);
    if (!o) { error = "cannot write " + path; return false; }
    const uint32_t dataSize = uint32_t(px.size()), fileSize = 54u + dataSize;
    const uint8_t header[54] = {'B', 'M',
        uint8_t(fileSize), uint8_t(fileSize >> 8), uint8_t(fileSize >> 16), uint8_t(fileSize >> 24), 0, 0, 0, 0, 54, 0, 0, 0,
        40, 0, 0, 0, uint8_t(W), uint8_t(W >> 8), uint8_t(W >> 16), uint8_t(W >> 24),
        uint8_t(H), uint8_t(H >> 8), uint8_t(H >> 16), uint8_t(H >> 24), 1, 0, 24, 0, 0, 0, 0, 0,
        uint8_t(dataSize), uint8_t(dataSize >> 8), uint8_t(dataSize >> 16), uint8_t(dataSize >> 24),
        0x13, 0x0B, 0, 0, 0x13, 0x0B, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    o.write(reinterpret_cast<const char *>(header), 54);
    o.write(reinterpret_cast<const char *>(px.data()), std::streamsize(px.size()));
    if (!o) { error = "write failed: " + path; return false; }
    return true;
}
} // namespace skyprep
