// DW5XL fork, issue 123 steps 2-3: see gs_native_world.h.
#include "gs_native_world.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ps2x::gs
{
void affineMultiply(const float a[3][4], const float b[3][4], float out[3][4])
{
    float r[3][4];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + (j == 3 ? a[i][3] : 0.0f);
    std::memcpy(out, r, sizeof(r));
}

bool affineInvert(const float m[3][4], float out[3][4])
{
    const double a = m[0][0], b = m[0][1], c = m[0][2], d = m[1][0], e = m[1][1], f = m[1][2], g = m[2][0], h = m[2][1],
                 i = m[2][2];
    const double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const double det = a * A + b * B + c * C;
    if (!(std::fabs(det) > 1e-18)) return false;
    const double s = 1.0 / det;
    const double r[3][3] = {{A * s, -(b * i - c * h) * s, (b * f - c * e) * s},
                            {B * s, (a * i - c * g) * s, -(a * f - c * d) * s},
                            {C * s, -(a * h - b * g) * s, (a * e - b * d) * s}};
    float o[3][4];
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col) o[row][col] = float(r[row][col]);
        o[row][3] = float(-(r[row][0] * m[0][3] + r[row][1] * m[1][3] + r[row][2] * m[2][3]));
    }
    std::memcpy(out, o, sizeof(o));
    return true;
}

namespace
{
void apply(const float m[3][4], const float *p, float *out)
{
    for (int r = 0; r < 3; ++r) out[r] = m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3];
}
} // namespace

int WorldCache::noteDraw(uint64_t key, bool ground, uint64_t frame, const float modelToView[3][4], const float *viewVerts,
                         size_t count, size_t strideFloats, const float *texels, const State *state)
{
    if (count < 3u || count % 3u != 0u) return -1;
    const auto found = m_byKey.find(key);
    if (found != m_byKey.end())
    {
        const Model &model = m_models[found->second];
        return model.triangles * 3u == count ? int(found->second) : -1;
    }
    float viewToModel[3][4];
    if (!affineInvert(modelToView, viewToModel)) return -1;
    auto it = m_candidates.find(key);
    if (it == m_candidates.end())
    {
        if (m_candidates.size() >= kMaxCandidates) m_candidates.clear();   // nothing is admitted from a flood of keys
        ++m_totals.candidates;
        Candidate c;
        c.ground = ground;
        c.frame = frame;
        c.verts.resize(count * 4u);
        c.texels.assign(texels, texels + count * 2u);
        for (size_t v = 0; v < count; ++v)
        {
            apply(viewToModel, viewVerts + v * strideFloats, &c.verts[v * 4u]);
            c.verts[v * 4u + 3u] = state ? 1.0f : 0.0f;
        }
        c.hasState = state != nullptr;
        if (state) c.state = *state;
        m_candidates.emplace(key, std::move(c));
        return -1;
    }
    Candidate &c = it->second;
    if (c.unstable || c.frame == frame) return -1;   // the same frame: a second draw of the same key, not a new sighting
    bool same = c.verts.size() == count * 4u && c.hasState == (state != nullptr);
    for (size_t v = 0; same && v < count; ++v)
    {
        float p[3];
        apply(viewToModel, viewVerts + v * strideFloats, p);
        for (int k = 0; k < 3; ++k) same = same && std::fabs(p[k] - c.verts[v * 4u + k]) <= kSameVertex;
    }
    if (!same)
    {
        c.unstable = true;   // the mesh changes between frames (animated): never cached
        ++m_totals.unstable;
        return -1;
    }
    admit(key, c);
    m_candidates.erase(it);
    return -1;   // this sighting is still drawn as before; instances from the next frame
}

void WorldCache::admit(uint64_t key, Candidate &c)
{
    const size_t triangles = c.verts.size() / 12u;
    if (m_verts.size() / 12u + triangles > kMaxArenaTriangles) return;
    Model model;
    model.key = key;
    model.ground = c.ground;
    model.admitted = true;
    model.first = uint32_t(m_verts.size() / 12u);
    model.triangles = uint32_t(triangles);
    float lo[3] = {c.verts[0], c.verts[1], c.verts[2]}, hi[3] = {lo[0], lo[1], lo[2]};
    for (size_t v = 0; v < c.verts.size(); v += 4u)
        for (int k = 0; k < 3; ++k)
        {
            lo[k] = std::min(lo[k], c.verts[v + k]);
            hi[k] = std::max(hi[k], c.verts[v + k]);
        }
    for (int k = 0; k < 3; ++k) model.centre[k] = 0.5f * (lo[k] + hi[k]);
    const float dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
    model.radius = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
    const float stateIndex = c.hasState ? float(m_states.size() + 1u) : 0.0f;
    if (c.hasState) m_states.push_back(c.state);
    for (size_t v = 0; v < c.verts.size(); v += 4u)
        m_verts.insert(m_verts.end(), {c.verts[v], c.verts[v + 1u], c.verts[v + 2u], stateIndex});
    m_texels.insert(m_texels.end(), c.texels.begin(), c.texels.end());
    const uint32_t index = uint32_t(m_models.size());
    m_models.push_back(model);
    m_byKey.emplace(key, index);
    m_newModels.push_back(index);
    ++m_totals.admitted;
}

std::vector<uint32_t> WorldCache::takeNewModels()
{
    std::vector<uint32_t> out;
    out.swap(m_newModels);
    return out;
}

void WorldCache::placeFrame(const std::vector<Instance> &drawn, const float worldToView[3][4], uint64_t frame)
{
    float viewToWorld[3][4];
    if (!affineInvert(worldToView, viewToWorld)) return;
    for (const Instance &in : drawn)
    {
        ++m_totals.drawnInstances;
        float modelToWorld[3][4];
        affineMultiply(viewToWorld, in.modelToView, modelToWorld);
        const float ax = std::sqrt(modelToWorld[0][0] * modelToWorld[0][0] + modelToWorld[1][0] * modelToWorld[1][0] +
                                   modelToWorld[2][0] * modelToWorld[2][0]);
        bool matched = false;
        auto range = m_placementsByModel.equal_range(in.model);
        for (auto it = range.first; it != range.second && !matched; ++it)
        {
            Placement &p = m_placements[it->second];
            if (p.lastFrame == frame) continue;   // already this frame's (two equal draws at one place: both kept)
            const float dx = p.modelToWorld[0][3] - modelToWorld[0][3], dy = p.modelToWorld[1][3] - modelToWorld[1][3],
                        dz = p.modelToWorld[2][3] - modelToWorld[2][3];
            if (dx * dx + dy * dy + dz * dz > kMatch * kMatch) continue;
            const float bx = std::sqrt(p.modelToWorld[0][0] * p.modelToWorld[0][0] + p.modelToWorld[1][0] * p.modelToWorld[1][0] +
                                       p.modelToWorld[2][0] * p.modelToWorld[2][0]);
            const float dot = p.modelToWorld[0][0] * modelToWorld[0][0] + p.modelToWorld[1][0] * modelToWorld[1][0] +
                              p.modelToWorld[2][0] * modelToWorld[2][0];
            if (!(ax > 0.0f && bx > 0.0f && dot >= kSameTurn * ax * bx)) continue;
            std::memcpy(p.modelToWorld, modelToWorld, sizeof(modelToWorld));
            p.lastFrame = frame;
            p.misses = 0;
            matched = true;
        }
        if (matched)
        {
            ++m_totals.matchedPlacements;
            continue;
        }
        if (m_placements.size() >= kMaxPlacements) continue;
        Placement p;
        p.model = in.model;
        std::memcpy(p.modelToWorld, modelToWorld, sizeof(modelToWorld));
        p.lastFrame = frame;
        m_placementsByModel.emplace(in.model, uint32_t(m_placements.size()));
        m_placements.push_back(p);
        ++m_totals.newPlacements;
    }
}

void WorldCache::unseen(const float worldToView[3][4], const float picture[4], const float rect[4], float radius, uint64_t frame,
                        std::vector<Instance> &out)
{
    float viewToWorld[3][4];
    if (!affineInvert(worldToView, viewToWorld)) return;
    const float camera[3] = {viewToWorld[0][3], viewToWorld[1][3], viewToWorld[2][3]};
    // the view's scale (world units to view units): radii in view space
    const float scale = std::sqrt(worldToView[0][0] * worldToView[0][0] + worldToView[0][1] * worldToView[0][1] +
                                  worldToView[0][2] * worldToView[0][2]);
    bool removed = false;
    for (Placement &p : m_placements)
    {
        if (p.lastFrame == frame) continue;
        if (frame - p.lastFrame > kForgetFrames)
        {
            p.lastFrame = 0;   // marked for removal
            ++m_totals.droppedOld;
            removed = true;
            continue;
        }
        const Model &model = m_models[p.model];
        float centre[3];
        apply(p.modelToWorld, model.centre, centre);
        const float dx = centre[0] - camera[0], dy = centre[1] - camera[1], dz = centre[2] - camera[2];
        if (dx * dx + dy * dy + dz * dz > radius * radius) continue;   // out of range: kept, not used
        Instance in;
        in.model = p.model;
        affineMultiply(worldToView, p.modelToWorld, in.modelToView);
        // in the picture? (its centre in front of the camera and projected inside the window): the game draws what
        // is there, so a placement there that was not drawn moved or went away
        float c[3];
        apply(in.modelToView, model.centre, c);
        const float mx = std::sqrt(in.modelToView[0][0] * in.modelToView[0][0] + in.modelToView[1][0] * in.modelToView[1][0] +
                                   in.modelToView[2][0] * in.modelToView[2][0]);
        const float r = model.radius * mx;
        (void)scale;
        if (c[2] > r + 1.0f)
        {
            const float x = picture[0] * c[0] / c[2] + picture[2], y = picture[1] * c[1] / c[2] + picture[3];
            if (x >= rect[0] && x <= rect[2] && y >= rect[1] && y <= rect[3])
            {
                if (p.lastMissFrame != frame)
                {
                    p.lastMissFrame = frame;
                    ++p.misses;
                }
                if (p.misses >= kMissFrames)
                {
                    p.lastFrame = 0;
                    ++m_totals.droppedInPicture;
                    removed = true;
                }
                continue;
            }
        }
        out.push_back(in);
        ++m_totals.cachedInstances;
    }
    if (removed)
    {
        std::vector<Placement> kept;
        kept.reserve(m_placements.size());
        m_placementsByModel.clear();
        for (const Placement &p : m_placements)
            if (p.lastFrame != 0)
            {
                m_placementsByModel.emplace(p.model, uint32_t(kept.size()));
                kept.push_back(p);
            }
        m_placements.swap(kept);
    }
}

void WorldCache::clear()
{
    if (!m_models.empty() || !m_placements.empty()) ++m_totals.clears;
    m_models.clear();
    m_byKey.clear();
    m_candidates.clear();
    m_newModels.clear();
    m_verts.clear();
    m_texels.clear();
    m_states.clear();
    m_placements.clear();
    m_placementsByModel.clear();
}
} // namespace ps2x::gs
