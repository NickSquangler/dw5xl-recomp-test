// DW5XL fork, issue 121 (2026-12-16): the sky's model - atmosphere, sun disc, cloud layer - shared by the sky
// passes (native_sky_bake.comp, native_sky.comp, native_rt.comp's misses) and the unit test (app/tests/sky_model_test.cpp
// compiles this same file as C++ through sky_model_cpp.h). Written in the subset both languages read: plain vec2/vec3
// members (.x .y .z, no swizzles), no in/out qualifiers, no constructors of structs, no integer types.
// Issue 144 (2026-12-18): a photo as the clear sky (sky_compose), three cloud layers (low Perlin-Worley cumulus and
// middle altocumulus baked, high cirrus live: sky_cirrus) and twinkling stars (sky_stars).
// Directions are in "up space": y up (the game's world has y down: the callers flip it). Distances in km.
// Atmosphere: single scattering by air (Rayleigh), haze (Mie) and ozone absorption along the view ray, the sun's
// light reaching each point through the air (Bruneton / Hillaire), plus a small multiple-scattering term; the result is
// radiance for a sun of irradiance 1, turned into a colour by sky_tone.

const float kSkyPi = 3.14159265;
#ifndef SKY_BEND
#define SKY_BEND 1.0
#endif
const float kEarthR = 6360.0, kAtmoR = 6460.0, kViewH = 0.2;   // km; the camera 200 m up
const float kRayleighH = 8.0, kMieH = 1.2;

struct SkyLook
{
	float haze;      // Mie amount (1 clear .. 3 hazy)
	float cover;     // cloud cover (0..1)
	float base;      // cloud layer bottom, km above the ground
	float top;       // cloud layer top, km
	float density;   // cloud density
	float grey;      // overcast: the sky's colour towards grey (0..1)
	float exposure;  // brightness
	float night;     // 0 day .. 1 night (the light is the moon's)
	float mid;       // issue 144: the middle layer's cover (altocumulus, 0..1)
	float midH;      // its height, km
	float cirrus;    // the high layer's cover (cirrus, 8 km, drawn live)
	float wisps;     // thin torn veils below the middle layer (0..1)
	float stars;     // the twinkling stars' strength (0 none .. 1 night)
};

vec3 sky_rayleigh_beta() { return vec3(5.802e-3, 13.558e-3, 33.1e-3); }
vec3 sky_ozone_beta() { return vec3(0.650e-3, 1.881e-3, 0.085e-3); }

// distance along a ray from radius r with cosine mu (to the vertical) to the sphere of radius R; -1: none ahead
float sky_ray_sphere(float r, float mu, float R)
{
	float d = r * r * (mu * mu - 1.0) + R * R;
	if (d < 0.0)
		return -1.0;
	float t = -r * mu + sqrt(d);
	return t > 0.0 ? t : -1.0;
}
// distance to the ground ahead (-1: the ray misses the ground)
float sky_ray_ground(float r, float mu)
{
	if (mu >= 0.0)
		return -1.0;
	float d = r * r * (mu * mu - 1.0) + kEarthR * kEarthR;
	if (d < 0.0)
		return -1.0;
	return -r * mu - sqrt(d);
}

float sky_ozone_density(float h) { return max(0.0, 1.0 - abs(h - 25.0) / 15.0); }

// extinction per km at height h (km)
vec3 sky_extinction(float h, float haze)
{
	float dr = exp(-h / kRayleighH), dm = exp(-h / kMieH);
	return sky_rayleigh_beta() * dr + vec3(4.4e-3 * haze * dm) + sky_ozone_beta() * sky_ozone_density(h);
}

// the sun's light reaching radius r with cosine muS to the sun (0 below the horizon of that point)
vec3 sky_sun_transmittance(float r, float muS, float haze)
{
	if (sky_ray_ground(r, muS) > 0.0)
		return vec3(0.0);
	float len = sky_ray_sphere(r, muS, kAtmoR);
	if (len <= 0.0)
		return vec3(1.0);
	vec3 depth = vec3(0.0);
	float dt = len / 6.0;
	for (int i = 0; i < 6; i++)
	{
		float t = (float(i) + 0.5) * dt;
		float ri = sqrt(t * t + 2.0 * r * muS * t + r * r);
		depth = depth + sky_extinction(ri - kEarthR, haze) * dt;
	}
	return exp(vec3(0.0) - depth);
}

float sky_phase_rayleigh(float nu) { return 3.0 / (16.0 * kSkyPi) * (1.0 + nu * nu); }
float sky_phase_hg(float nu, float g)
{
	float k = 1.0 + g * g - 2.0 * g * nu;
	return (1.0 - g * g) / (4.0 * kSkyPi * k * sqrt(k));
}

// radiance seen along (cosine mu to the vertical), the sun at cosine muS to the vertical and nu to the view; 16 steps
// to the atmosphere's top (or the ground)
vec3 sky_atmosphere(float mu, float muS, float nu, float haze)
{
	float r = kEarthR + kViewH;
	float tg = sky_ray_ground(r, mu);
	float len = tg > 0.0 ? tg : sky_ray_sphere(r, mu, kAtmoR);
	if (len <= 0.0)
		return vec3(0.0);
	len = min(len, 400.0);
	float dt = len / 16.0;
	vec3 depth = vec3(0.0), sum = vec3(0.0);
	float pr = sky_phase_rayleigh(nu), pm = sky_phase_hg(nu, 0.8);
	for (int i = 0; i < 16; i++)
	{
		float t = (float(i) + 0.5) * dt;
		float ri = sqrt(t * t + 2.0 * r * mu * t + r * r);
		float h = ri - kEarthR;
		float muSi = (r * muS + t * nu) / ri;
		vec3 ext = sky_extinction(h, haze);
		vec3 tView = exp(vec3(0.0) - (depth + ext * (0.5 * dt)));
		vec3 sun = sky_sun_transmittance(ri, muSi, haze);
		vec3 scatterR = sky_rayleigh_beta() * exp(-h / kRayleighH);
		float scatterM = 3.996e-3 * haze * exp(-h / kMieH);
		// multiple scattering, cheaply: light scattered before, isotropic, while the sun is up at that point
		float ms = 0.25 * clamp(muSi * 4.0 + 0.3, 0.0, 1.0);
		sum = sum + tView * (sun * (scatterR * pr + vec3(scatterM * pm)) + (scatterR + vec3(scatterM)) * (ms / (4.0 * kSkyPi))) * dt;
		depth = depth + ext * dt;
	}
	return sum;
}

// the sun's (or moon's) colour as seen from the camera: its light through the air (orange when low)
vec3 sky_sun_colour(float muS, float haze)
{
	return sky_sun_transmittance(kEarthR + kViewH, max(muS, 0.02), haze);
}

// radiance -> colour (0..1): the sun's irradiance and the look's exposure, a soft shoulder, overcast greyer
vec3 sky_tone(vec3 radiance, SkyLook look)
{
	float sunPower = mix(30.0, 1.2, look.night);
	vec3 c = vec3(1.0) - exp(vec3(0.0) - radiance * (sunPower * look.exposure));
	float g = dot(c, vec3(0.3, 0.59, 0.11));
	c = mix(c, vec3(g), look.grey);
	vec3 nightTint = vec3(0.55, 0.7, 1.0);
	return mix(c, c * nightTint, look.night);
}

// the sun disc: 0.6 degrees across, dimmer towards its edge (limb darkening, u = 0.6); cosAngle to its centre
float sky_sun_disc(float cosAngle)
{
	const float radius = 0.00524;   // 0.3 degrees in radians
	float a = sqrt(max(0.0, 2.0 * (1.0 - cosAngle)));   // the angle (small)
	if (a >= radius)
		return 0.0;
	float q = a / radius;
	float limb = 1.0 - 0.6 * (1.0 - sqrt(1.0 - q * q));
	float edge = clamp((radius - a) / (radius * 0.08), 0.0, 1.0);   // a soft edge, about 8 % of the radius
	return limb * edge;
}

// clouds -----------------------------------------------------------------------------------------------------------
float sky_hash13(vec3 p)
{
	// Dave Hoskins' hash without sine (the same on GPUs and CPUs within float rounding)
	vec3 q = vec3(fract(p.x * 0.1031), fract(p.y * 0.1031), fract(p.z * 0.1031));
	float d = dot(q, vec3(q.y, q.z, q.x) + vec3(33.33));
	q = q + vec3(d);
	return fract((q.x + q.y) * q.z);
}

float sky_noise3(vec3 p)
{
	vec3 i = floor(p), f = p - floor(p);
	vec3 u = f * f * (vec3(3.0) - f * 2.0);
	float n000 = sky_hash13(i), n100 = sky_hash13(i + vec3(1.0, 0.0, 0.0));
	float n010 = sky_hash13(i + vec3(0.0, 1.0, 0.0)), n110 = sky_hash13(i + vec3(1.0, 1.0, 0.0));
	float n001 = sky_hash13(i + vec3(0.0, 0.0, 1.0)), n101 = sky_hash13(i + vec3(1.0, 0.0, 1.0));
	float n011 = sky_hash13(i + vec3(0.0, 1.0, 1.0)), n111 = sky_hash13(i + vec3(1.0, 1.0, 1.0));
	float a = mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y);
	float b = mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y);
	return mix(a, b, u.z);
}

float sky_fbm3(vec3 p)
{
	float s = 0.0, a = 0.5;
	for (int i = 0; i < 4; i++)
	{
		s = s + a * sky_noise3(p);
		p = p * 2.03 + vec3(17.1, 3.7, 9.3);
		a = a * 0.5;
	}
	return s / 0.9375;
}


// issue 144: Perlin (gradient) noise, about 0..1
vec3 sky_grad(vec3 i)
{
	return vec3(sky_hash13(i), sky_hash13(i + vec3(31.7, 11.3, 57.1)), sky_hash13(i + vec3(7.9, 43.3, 23.5))) * 2.0 - vec3(1.0);
}
float sky_perlin3(vec3 p)
{
	vec3 i = floor(p), f = p - floor(p);
	vec3 u = f * f * f * (f * (f * 6.0 - vec3(15.0)) + vec3(10.0));
	float n000 = dot(sky_grad(i), f);
	float n100 = dot(sky_grad(i + vec3(1.0, 0.0, 0.0)), f - vec3(1.0, 0.0, 0.0));
	float n010 = dot(sky_grad(i + vec3(0.0, 1.0, 0.0)), f - vec3(0.0, 1.0, 0.0));
	float n110 = dot(sky_grad(i + vec3(1.0, 1.0, 0.0)), f - vec3(1.0, 1.0, 0.0));
	float n001 = dot(sky_grad(i + vec3(0.0, 0.0, 1.0)), f - vec3(0.0, 0.0, 1.0));
	float n101 = dot(sky_grad(i + vec3(1.0, 0.0, 1.0)), f - vec3(1.0, 0.0, 1.0));
	float n011 = dot(sky_grad(i + vec3(0.0, 1.0, 1.0)), f - vec3(0.0, 1.0, 1.0));
	float n111 = dot(sky_grad(i + vec3(1.0, 1.0, 1.0)), f - vec3(1.0, 1.0, 1.0));
	float a = mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y);
	float b = mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y);
	return clamp(0.5 + 0.9 * mix(a, b, u.z), 0.0, 1.0);
}
float sky_perlin_fbm(vec3 p)
{
	return 0.57 * sky_perlin3(p) + 0.29 * sky_perlin3(p * 2.02 + vec3(5.3, 1.1, 8.7)) + 0.14 * sky_perlin3(p * 4.07 + vec3(2.9, 6.6, 3.3));
}
// Worley (cell) noise: 1 at a cell's point, falling to 0 a cell away (the 8 cells round the nearest corner: points
// kept within 0.15..0.85 of their cell, so the nearest is almost always among them)
float sky_worley3(vec3 p)
{
	vec3 c = floor(p - vec3(0.5));
	float best = 9.0;
	for (int k = 0; k < 8; k++)
	{
		vec3 o = vec3(float(k - 2 * (k / 2)), float((k / 2) - 2 * (k / 4)), float(k / 4));
		vec3 cell = c + o;
		vec3 q = cell + vec3(0.15) + vec3(sky_hash13(cell), sky_hash13(cell + vec3(19.1, 7.7, 3.1)), sky_hash13(cell + vec3(4.3, 27.9, 13.7))) * 0.7;
		vec3 d = p - q;
		best = min(best, dot(d, d));
	}
	return 1.0 - clamp(sqrt(best), 0.0, 1.0);
}
float sky_remap(float v, float lo, float hi, float a, float b) { return a + (v - lo) / max(hi - lo, 1e-4) * (b - a); }

// the low layer's density at a point (km; y = height above the ground): Perlin-Worley cumulus. Perlin noise groups
// them, Worley cells make the puffs, flat bellies and rounded tops; detail 0: without the fine erosion (light march)
float sky_cloud_density(vec3 p, SkyLook look, float detail)
{
	float hf = (p.y - look.base) / max(look.top - look.base, 0.05);
	if (hf <= 0.0 || hf >= 1.0)
		return 0.0;
	vec3 q = vec3(p.x * 0.9, p.y, p.z);
	// where clouds are: large groups (about 10 km)
	float groups = sky_perlin_fbm(vec3(q.x * 0.13, 0.37, q.z * 0.13));
	float cover = clamp(sky_remap(groups, 0.62 - look.cover * 0.55, 0.85, 0.0, 1.0), 0.0, 1.0);
	// the shape: Perlin remapped by Worley puffs (about 1.5 km and 0.6 km)
	float w = 0.62 * sky_worley3(q * 0.95) + 0.38 * sky_worley3(q * 2.3 + vec3(3.7, 1.9, 8.1));
	float perlin = sky_perlin3(q * 0.5 + vec3(1.3, 0.0, 4.4));
	float shape = clamp(sky_remap(perlin, w - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);
	// flat bellies, rounded tops: the cover thins with height
	float profile = smoothstep(0.0, 0.07, hf) * (1.0 - smoothstep(0.35, 1.0, hf));
	float c = cover * mix(1.0, 0.6, hf);
	float d = clamp(sky_remap(shape * profile, 1.0 - c, 1.0, 0.0, 1.0), 0.0, 1.0);
	if (d <= 0.0)
		return 0.0;
	if (detail > 0.5)
	{
		// frayed, billowing edges: fine Worley eats the thin parts (more at the bottom: wispy bellies)
		float e = sky_worley3(q * 6.0 + vec3(9.1, 2.3, 5.5));
		d = clamp(sky_remap(d, (1.0 - e) * mix(0.3, 0.15, hf), 1.0, 0.0, 1.0), 0.0, 1.0);
	}
	return d * look.density;
}

// the low clouds seen along dir (up space, dir.y > 0) from the camera: x scattered light (as radiance for sun 1, rgb in
// colour of the light), w how much of what is behind shows through (1 clear sky)
vec4 sky_clouds(vec3 dir, vec3 sunDir, vec3 sunLight, vec3 ambient, SkyLook look, float steps)
{
	if (dir.y <= 0.01 || look.cover <= 0.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	float r = kEarthR + kViewH;
	float t0 = sky_ray_sphere(r, dir.y, kEarthR + look.base);
	float t1 = sky_ray_sphere(r, dir.y, kEarthR + look.top);
	if (t0 < 0.0 || t1 <= t0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	t1 = min(t1, t0 + 12.0);   // issue 144: short steps (about 0.2 km), no stripes
	if (t0 > 90.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	float dt = (t1 - t0) / steps;
	float trans = 1.0;
	vec3 light = vec3(0.0);
	float nu = dot(dir, sunDir);
	float overcast = clamp((look.cover - 0.6) / 0.25, 0.0, 1.0);
	// a silver lining towards the sun, a little back-scatter (1 = isotropic)
	float phase = mix(sky_phase_hg(nu, mix(0.65, 0.3, overcast)), sky_phase_hg(nu, -0.2), 0.3) * 4.0 * kSkyPi;
	sunLight = sunLight * mix(1.0, 0.45, overcast);
	float sigma = 7.0;   // extinction per km at density 1 (issue 144: solid puffs)
	float jitter = sky_hash13(dir * 913.0);   // against banding
	for (int i = 0; i < 64; i++)
	{
		if (float(i) >= steps || trans < 0.02)
			break;
		float t = t0 + (float(i) + jitter) * dt;
		vec3 p = dir * t;
		p.y = p.y + kViewH;
		float d = sky_cloud_density(p, look, 1.0);
		if (d <= 0.0)
			continue;
		// light march towards the sun: 4 steps, longer each
		float od = 0.0, lt = 0.0, ls = 0.06;
		for (int j = 0; j < 4; j++)
		{
			lt = lt + ls;
			od = od + sky_cloud_density(p + sunDir * lt, look, 0.0) * ls;
			ls = ls * 2.0;
		}
		float beer = max(exp(-sigma * od), 0.25 * exp(-sigma * 0.25 * od));   // light deep inside still glows a little
		float powder = 1.0 - exp(-2.0 * sigma * d * 0.15);
		float hf = clamp((p.y - look.base) / max(look.top - look.base, 0.05), 0.0, 1.0);
		vec3 lit = sunLight * (beer * mix(0.7, 1.0, powder) * phase) + ambient * mix(0.5, 1.1, hf);   // darker bellies
		float stepT = exp(-sigma * d * dt);
		light = light + lit * (trans * (1.0 - stepT));
		trans = trans * stepT;
	}
	// far clouds fade into the air (aerial perspective)
	float fade = exp(-t0 / 55.0);
	return vec4(light.x * fade, light.y * fade, light.z * fade, mix(1.0, trans, fade));
}

// the middle layer (issue 144): altocumulus, a flat sheet of small puffs in broken rows at look.midH
vec4 sky_mid(vec3 dir, vec3 sunDir, vec3 sunLight, vec3 ambient, SkyLook look)
{
	if (dir.y <= 0.01 || look.mid <= 0.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	float t = sky_ray_sphere(kEarthR + kViewH, dir.y, kEarthR + look.midH);
	if (t < 0.0 || t > 140.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	vec3 p = dir * t;
	float cov = sky_perlin_fbm(vec3(p.x * 0.05, 2.9, p.z * 0.05));
	cov = clamp(sky_remap(cov, 0.6 - look.mid * 0.4, 0.75, 0.0, 1.0), 0.0, 1.0);
	float rows = 0.5 + 0.5 * sin(p.z * 2.2 + p.x * 0.6 + 5.0 * sky_perlin3(vec3(p.x * 0.15, 7.7, p.z * 0.15)));
	vec3 q = vec3(p.x * 1.4, 0.5, p.z * 2.0);
	float puffs = 0.65 * sky_worley3(q) + 0.35 * sky_worley3(q * 2.3 + vec3(4.1, 0.0, 2.2));
	float d = clamp(sky_remap(puffs * mix(1.0, rows, 0.45) * cov, 0.35, 0.75, 0.0, 1.0), 0.0, 1.0);
	if (d <= 0.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	// the side away from the sun darker: the puff once more, a little towards the sun
	vec3 s = vec3(sunDir.x, 0.0, sunDir.z) * 0.25;
	vec3 q2 = vec3((p.x + s.x) * 1.4, 0.5, (p.z + s.z) * 2.0);
	float d2 = 0.65 * sky_worley3(q2) + 0.35 * sky_worley3(q2 * 2.3 + vec3(4.1, 0.0, 2.2));
	float nu = dot(dir, sunDir);
	float phase = mix(sky_phase_hg(nu, 0.6), sky_phase_hg(nu, -0.2), 0.3) * 4.0 * kSkyPi;
	float shade = mix(0.55, 1.0, clamp(1.0 - (d2 - puffs) * 3.0, 0.0, 1.0));
	vec3 lit = sunLight * (phase * shade * 0.8) + ambient * 0.85;
	float alpha = clamp(d * 1.4, 0.0, 0.9) * exp(-t / 90.0);
	return vec4(lit.x * alpha, lit.y * alpha, lit.z * alpha, 1.0 - alpha);
}

// thin wisps (issue 144, owner: thin wispy clouds for layering): torn, stretched veils a little below the middle layer,
// half see-through, in front of the photo and the middle layer, behind the low puffs
vec4 sky_wisps(vec3 dir, vec3 sunDir, vec3 sunLight, vec3 ambient, SkyLook look)
{
	if (dir.y <= 0.01 || look.wisps <= 0.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	float t = sky_ray_sphere(kEarthR + kViewH, dir.y, kEarthR + look.midH - 0.7);
	if (t < 0.0 || t > 140.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	vec3 p = dir * t;
	float u = 0.9 * p.x - 0.44 * p.z, v = 0.44 * p.x + 0.9 * p.z;
	float warp = sky_perlin3(vec3(u * 0.08, 3.3, v * 0.12)) - 0.5;
	float n = sky_fbm3(vec3(u * 0.12, 6.2, (v + warp * 9.0) * 0.45));
	float groups = sky_perlin3(vec3(u * 0.03, 8.4, v * 0.04));
	float d = clamp((n * mix(0.75, 1.25, groups) - (0.82 - look.wisps * 0.35)) * 3.0, 0.0, 1.0);
	if (d <= 0.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	d = d * (0.55 + 0.45 * sky_noise3(vec3(u * 1.1, 1.0, v * 3.0)));   // torn strands
	float nu = dot(dir, sunDir);
	float phase = mix(sky_phase_hg(nu, 0.7), 1.0 / (4.0 * kSkyPi), 0.4) * 4.0 * kSkyPi;
	vec3 lit = sunLight * (phase * 0.85) + ambient * 0.9;
	float alpha = d * 0.5 * exp(-t / 100.0);
	return vec4(lit.x * alpha, lit.y * alpha, lit.z * alpha, 1.0 - alpha);
}

// the high layer (issue 144): cirrus streaks at 8 km, drifting with the wind (time in seconds); drawn live by the sky
// pass. x: light (radiance for sun 1, already times the cover), w: how much shows through
vec4 sky_cirrus(vec3 dir, vec3 sunDir, vec3 sunLight, vec3 ambient, SkyLook look, float time)
{
	if (dir.y <= 0.01 || look.cirrus <= 0.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	float t = sky_ray_sphere(kEarthR + kViewH, dir.y, kEarthR + 8.0);
	if (t < 0.0 || t > 260.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	vec3 p = dir * t;
	float drift = time * 0.015;   // km a second (seen from far below: slow)
	float u = 0.8 * p.x + 0.6 * p.z + drift, v = -0.6 * p.x + 0.8 * p.z;
	float warp = sky_perlin3(vec3(u * 0.02, 1.3, v * 0.04)) - 0.5;
	float n = sky_fbm3(vec3(u * 0.03, 4.1, (v + warp * 40.0) * 0.15));
	float big = sky_perlin3(vec3(u * 0.008, 9.1, v * 0.012));
	float d = clamp((n * mix(0.7, 1.3, big) - (0.85 - look.cirrus * 0.5)) * 3.0, 0.0, 1.0);
	if (d <= 0.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	d = d * (0.6 + 0.4 * sky_noise3(vec3(u * 0.6, 2.0, v * 2.5)));   // fine strands
	float nu = dot(dir, sunDir);
	float phase = mix(sky_phase_hg(nu, 0.8), 1.0 / (4.0 * kSkyPi), 0.5) * 4.0 * kSkyPi;   // ice: a strong forward glow
	vec3 lit = sunLight * (phase * 0.9) + ambient * 0.7;
	float alpha = d * 0.6 * exp(-t / 160.0);
	return vec4(lit.x * alpha, lit.y * alpha, lit.z * alpha, 1.0 - alpha);
}

// a glimmer of stars (issue 144): about 3000 brighter stars fixed in the sky, each twinkling softly at its own pace
// (faster near the horizon), never fully off. dir: the direction seen (up space); returns their light (0..1 colour)
vec3 sky_stars(vec3 dir, float time, float strength)
{
	if (strength <= 0.0 || dir.y <= 0.0)
		return vec3(0.0);
	float az = atan(dir.x, dir.z) * (180.0 / kSkyPi);
	float el = atan(dir.y, sqrt(dir.x * dir.x + dir.z * dir.z)) * (180.0 / kSkyPi);
	vec3 sum = vec3(0.0);
	float ce = floor(el);
	float cosEl = max(cos(el * kSkyPi / 180.0), 0.05);
	for (int k = 0; k < 4; k++)
	{
		float oy = float(k / 2), ox = float(k - 2 * (k / 2));
		vec3 cell = vec3(floor(az) + ox - (fract(az) < 0.5 ? 1.0 : 0.0), ce + oy - (fract(el) < 0.5 ? 1.0 : 0.0), 3.0);
		float h = sky_hash13(cell);
		if (h > 0.09)   // about 9 % of the 1 x 1 degree cells: some 3000 over the upper half
			continue;
		float sa = cell.x + 0.5 + (sky_hash13(cell + vec3(1.7, 0.0, 0.0)) - 0.5) * 0.8;
		float se = cell.y + 0.5 + (sky_hash13(cell + vec3(0.0, 2.3, 0.0)) - 0.5) * 0.8;
		float da = (az - sa) * cosEl, de = el - se;
		float dist2 = da * da + de * de;
		float mag = sky_hash13(cell + vec3(5.1, 3.3, 0.0));   // 0 bright .. 1 faint
		float size = mix(0.07, 0.035, mag);                   // degrees
		float core = exp(-dist2 / (size * size));
		if (core < 0.003)
			continue;
		float rate = mix(1.0, 4.0, sky_hash13(cell + vec3(0.0, 0.0, 9.9))) * mix(1.6, 1.0, clamp(se / 30.0, 0.0, 1.0));
		float ph = sky_hash13(cell + vec3(8.8, 1.2, 0.0)) * 6.2832;
		float tw = 0.5 + 0.25 * sin(time * rate * 6.2832 + ph) + 0.25 * sin(time * rate * 3.7 + ph * 2.3);
		tw = mix(0.35, 1.0, tw);
		float b = mix(1.0, 0.18, sqrt(mag)) * tw;
		// colours: blue-white to warm
		float tint = sky_hash13(cell + vec3(3.3, 9.1, 0.0));
		vec3 col = tint < 0.3 ? vec3(0.75, 0.85, 1.0) : (tint > 0.85 ? vec3(1.0, 0.85, 0.65) : vec3(1.0, 0.97, 0.92));
		// at dusk and dawn (strength < 1) only the brightest, high up
		float shows = clamp((strength - mag) * 4.0, 0.0, 1.0) * clamp(se / 8.0, 0.0, 1.0);
		sum = sum + col * (core * b * shows);
	}
	return sum;
}

// the panorama's layout: u across longitude (atan2(x, z)), v = sqrt(height of the direction) over the upper half
vec3 sky_panorama_dir(float u, float v)
{
	float lon = (u - 0.5) * 2.0 * kSkyPi;
	float up = v * v;
	float across = sqrt(max(0.0, 1.0 - up * up));
	return vec3(sin(lon) * across, up, cos(lon) * across);
}
vec2 sky_panorama_uv(vec3 dir)
{
	float lon = atan(dir.x, dir.z);
	return vec2(lon / (2.0 * kSkyPi) + 0.5, sqrt(clamp(dir.y, 0.0, 1.0)));
}

// where the battle sky reads the panorama for a direction (up space): issue 121, owner 2026-12-16 ("bend the dome"):
// the battle camera sees only the first few degrees above the horizon, where a real cloud layer is a far, plain
// underside; the panorama is read higher up there (height h at sqrt(h): 3 degrees shows the sky at 13, 10 at 25), so
// the clouds come down to the horizon as on a dome. The texture coordinate as sampled (row 0 = the zenith).
// issue 144: how strongly the dome is bent (issue 121: 0.5, the square root); 1 = not at all
const float kSkyBend = SKY_BEND;
vec3 sky_bend(vec3 dUp)
{
	float bent = pow(max(dUp.y, 0.0), kSkyBend);
	float across = sqrt(max(1.0 - bent * bent, 0.0)) / sqrt(max(dUp.x * dUp.x + dUp.z * dUp.z, 1e-12));
	return vec3(dUp.x * across, bent, dUp.z * across);
}
vec2 sky_dome_texcoord(vec3 dUp)
{
	vec2 uv = sky_panorama_uv(sky_bend(dUp));
	return vec2(uv.x, 1.0 - uv.y);
}

// issue 144: the bent read's other side: the direction seen for a panorama direction (its height squared), where the
// photo is read so the photo is not bent (the clouds are)
vec3 sky_unbend(vec3 d)
{
	float seen = pow(max(d.y, 0.0), 1.0 / kSkyBend);
	float across = sqrt(max(1.0 - seen * seen, 0.0)) / sqrt(max(d.x * d.x + d.z * d.z, 1e-12));
	return vec3(d.x * across, seen, d.z * across);
}
// where a photo (rows topDeg .. bottomDeg, its sun turned by rot radians) is read for a direction seen (texture
// coordinates; u wraps, v kept off the edge rows)
float sky_photo_u(vec3 seen, float rot)
{
	float phi = atan(seen.x, seen.z) + rot;
	return fract(phi / (2.0 * kSkyPi));
}
float sky_photo_v(vec3 seen, float topDeg, float bottomDeg, float rows)
{
	float el = atan(seen.y, sqrt(seen.x * seen.x + seen.z * seen.z)) * (180.0 / kSkyPi);
	return clamp((topDeg - el) / (topDeg - bottomDeg), 0.5 / rows, 1.0 - 0.5 / rows);
}

// the whole sky in a direction (up space; for the panorama: the bent direction), without the sun disc: the clear sky
// (the photo's radiance when hasPhoto, else the computed atmosphere), the middle and low clouds over it, as a colour;
// w: how much of the clear sky shows (for the sun disc, the stars and the cirrus)
vec4 sky_compose(vec3 dir, vec3 sunDir, SkyLook look, float cloudSteps, vec3 photoRad, float hasPhoto)
{
	float mu = dir.y, muS = sunDir.y, nu = dot(dir, sunDir);
	vec3 rad = hasPhoto > 0.5 ? photoRad : sky_atmosphere(max(mu, 0.0), muS, nu, look.haze);
	vec3 sunLight = sky_sun_colour(muS, look.haze) * mix(1.0, 0.15, clamp(-muS * 6.0, 0.0, 1.0));
	// the clouds' ambient light: the sky overhead (radiance)
	vec3 amb = sky_atmosphere(1.0, muS, muS, look.haze) * 4.0 * kSkyPi * 1.2;
	vec4 mid = cloudSteps > 0.0 ? sky_mid(dir, sunDir, sunLight, amb, look) : vec4(0.0, 0.0, 0.0, 1.0);
	vec4 cl = cloudSteps > 0.0 ? sky_clouds(dir, sunDir, sunLight, amb, look, cloudSteps) : vec4(0.0, 0.0, 0.0, 1.0);
	// cloud light as radiance: sunlight 1 spread over the sphere
	const float k = 3.3 / (4.0 * kSkyPi);   // tuned (issue 121: 2.6; issue 144, owner: a bit brighter)
	vec4 wisp = cloudSteps > 0.0 ? sky_wisps(dir, sunDir, sunLight, amb, look) : vec4(0.0, 0.0, 0.0, 1.0);
	vec3 behind = rad * mid.w + vec3(mid.x, mid.y, mid.z) * k;
	behind = behind * wisp.w + vec3(wisp.x, wisp.y, wisp.z) * k;
	vec3 c = sky_tone(behind * cl.w + vec3(cl.x, cl.y, cl.z) * k, look);
	return vec4(c.x, c.y, c.z, cl.w * mid.w * wisp.w);
}
vec4 sky_colour(vec3 dir, vec3 sunDir, SkyLook look, float cloudSteps)
{
	return sky_compose(dir, sunDir, look, cloudSteps, vec3(0.0), 0.0);
}
// a photo's radiance (its texel) in the model's units: scaled so that sky_tone gives its horizon the brightness asked
// for (photoScale = -ln(1 - target) / horizon luminance, worked out by the renderer)
vec3 sky_photo_radiance(vec3 texel, float photoScale, SkyLook look)
{
	return texel * (photoScale / (mix(30.0, 1.2, look.night) * look.exposure));
}
// the cirrus over a baked texel (pano: its colour and how much clear sky shows), in colour: a thin veil, so mixed over
// the clear sky the panorama shows there
vec4 sky_with_cirrus(vec4 pano, vec3 dir, vec3 sunDir, SkyLook look, float time)
{
	if (look.cirrus <= 0.0 || dir.y <= 0.01)
		return pano;
	float muS = sunDir.y;
	vec3 sunLight = sky_sun_colour(muS, look.haze) * mix(1.0, 0.15, clamp(-muS * 6.0, 0.0, 1.0));
	vec3 amb = sky_atmosphere(1.0, muS, muS, look.haze) * 4.0 * kSkyPi * 1.2;
	vec4 ci = sky_cirrus(dir, sunDir, sunLight, amb, look, time);
	float a = 1.0 - ci.w;
	if (a <= 0.0)
		return pano;
	vec3 lit = sky_tone(vec3(ci.x, ci.y, ci.z) * (2.6 / (4.0 * kSkyPi)) / a, look);
	float m = a * pano.w;
	return vec4(mix(pano.x, lit.x, m), mix(pano.y, lit.y, m), mix(pano.z, lit.z, m), pano.w * (1.0 - 0.6 * a));
}

// the five looks (issue 121 step 1, issue 144: three layers each): 0 day, 1 overcast, 2 dusk, 3 dawn, 4 night
SkyLook sky_look(float kind)
{
	SkyLook l;
	l.haze = 1.0; l.cover = 0.52; l.base = 1.4; l.top = 3.0; l.density = 2.0; l.grey = 0.0; l.exposure = 1.0; l.night = 0.0;
	l.mid = 0.2; l.midH = 4.2; l.cirrus = 0.45; l.stars = 0.0; l.wisps = 0.55;
	if (kind > 0.5 && kind < 1.5)        // overcast: low, thick, grey; the photo barely shows
	{
		l.haze = 2.5; l.cover = 0.92; l.base = 1.0; l.top = 3.2; l.density = 3.0; l.grey = 0.55; l.exposure = 0.8;
		l.mid = 0.55; l.cirrus = 0.0; l.wisps = 0.3;
	}
	else if (kind > 1.5 && kind < 3.5)   // dusk, dawn: mostly high cirrus lit orange, a little middle
	{
		l.haze = kind < 2.5 ? 1.6 : 1.3; l.cover = 0.2; l.base = 1.8; l.top = 3.2; l.density = 1.4;
		l.mid = kind < 2.5 ? 0.35 : 0.28; l.midH = 4.6; l.cirrus = kind < 2.5 ? 0.7 : 0.6; l.stars = 0.35; l.wisps = 0.45;
	}
	else if (kind > 3.5)                 // night: thin low clouds lit by the moon, stars
	{
		l.cover = 0.25; l.density = 1.0; l.night = 1.0; l.exposure = 1.0; l.mid = 0.12; l.cirrus = 0.2; l.stars = 1.0; l.wisps = 0.3;
	}
	return l;
}

// the sky pass on a panorama texel (issue 144): the cirrus (at the bent direction, as the baked clouds), the stars and
// the sun disc or moon (at the direction seen; none when the photo keeps its own: photoSun 1), in colour
vec3 sky_pass(vec4 pano, vec3 seen, vec3 sunDir, SkyLook look, float time, float photoSun)
{
	vec4 s = sky_with_cirrus(pano, sky_bend(seen), sunDir, look, time);
	vec3 col = vec3(s.x, s.y, s.z);
	float through = s.w;
	col = col + sky_stars(seen, time, look.stars) * (through * smoothstep(0.0, 0.15, seen.y));
	if (photoSun < 0.5)
	{
		float cosA = dot(seen, sunDir);
		float disc = sky_sun_disc(cosA);
		vec3 discColour = look.night > 0.5 ? vec3(0.85, 0.9, 1.0) * 0.9 : sky_sun_colour(sunDir.y, look.haze) * 4.0;
		if (look.night > 0.5)
			col = col + vec3(0.6, 0.7, 0.9) * ((pow(max(cosA, 0.0), 300.0) * 0.25 + pow(max(cosA, 0.0), 30.0) * 0.04) * through);
		col = col + discColour * (disc * through);
	}
	return col;
}
