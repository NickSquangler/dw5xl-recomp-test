// DW5XL fork, issue 121 (2026-12-16): the sky's model - atmosphere, sun disc, cloud layer - shared by the sky
// passes (native_sky_bake.comp, native_sky.comp, native_rt.comp's misses) and the unit test (app/tests/sky_model_test.cpp
// compiles this same file as C++ through sky_model_cpp.h). Written in the subset both languages read: plain vec2/vec3
// members (.x .y .z, no swizzles), no in/out qualifiers, no constructors of structs, no integer types.
// Directions are in "up space": y up (the game's world has y down: the callers flip it). Distances in km.
// Atmosphere: single scattering by air (Rayleigh), haze (Mie) and ozone absorption along the view ray, the sun's
// light reaching each point through the air (Bruneton / Hillaire), plus a small multiple-scattering term; the result is
// radiance for a sun of irradiance 1, turned into a colour by sky_tone.

const float kSkyPi = 3.14159265;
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

// cloud density at a point (km; y = height above the ground)
float sky_cloud_density(vec3 p, SkyLook look)
{
	float hf = (p.y - look.base) / max(look.top - look.base, 0.05);
	if (hf <= 0.0 || hf >= 1.0)
		return 0.0;
	// thin in the middle of the layer, fading out at its top and bottom (wisps, not towers)
	float profile = clamp(hf * 4.0, 0.0, 1.0) * clamp((1.0 - hf) * 3.0, 0.0, 1.0);
	// stretched along the wind (x): streaks rather than round heaps
	vec3 q = vec3(p.x * 0.055, p.y * 0.3, p.z * 0.14);
	float shape = clamp((sky_fbm3(q) - 0.5) * 1.6 + 0.5, 0.0, 1.0);
	float d = clamp((shape - (1.0 - look.cover)) / max(look.cover, 0.05), 0.0, 1.0) * profile;
	if (d <= 0.0)
		return 0.0;
	// frayed edges: two finer octaves, also stretched, eat the thin parts
	vec3 r = vec3(q.x * 5.3, q.y * 3.1, q.z * 4.1) + vec3(5.2, 1.3, 7.7);
	float detail = 0.65 * sky_noise3(r) + 0.35 * sky_noise3(r * 2.7 + vec3(3.1, 7.4, 1.9));
	d = clamp(d - (1.0 - d * 0.5) * detail * 0.7, 0.0, 1.0);
	// thin looks fray into wisps (d squared); an overcast deck stays solid
	return mix(d * d, d, clamp((look.cover - 0.6) / 0.25, 0.0, 1.0)) * look.density;
}

// the clouds seen along dir (up space, dir.y > 0) from the camera: x scattered light (as radiance for sun 1, rgb in
// colour of the light), w how much of what is behind shows through (1 clear sky)
vec4 sky_clouds(vec3 dir, vec3 sunDir, vec3 sunLight, vec3 ambient, SkyLook look, float steps)
{
	if (dir.y <= 0.01)
		return vec4(0.0, 0.0, 0.0, 1.0);
	float r = kEarthR + kViewH;
	float t0 = sky_ray_sphere(r, dir.y, kEarthR + look.base);
	float t1 = sky_ray_sphere(r, dir.y, kEarthR + look.top);
	if (t0 < 0.0 || t1 <= t0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	t1 = min(t1, t0 + 25.0);
	if (t0 > 80.0)
		return vec4(0.0, 0.0, 0.0, 1.0);
	float dt = (t1 - t0) / steps;
	float trans = 1.0;
	vec3 light = vec3(0.0);
	float nu = dot(dir, sunDir);
	// an overcast deck spreads the sun's light: a weaker forward glow and less direct light (no white wall towards the sun)
	float overcast = clamp((look.cover - 0.6) / 0.25, 0.0, 1.0);
	float phase = mix(sky_phase_hg(nu, mix(0.6, 0.3, overcast)), sky_phase_hg(nu, -0.2), 0.3) * 4.0 * kSkyPi;   // 1 = isotropic
	sunLight = sunLight * mix(1.0, 0.45, overcast);
	float sigma = 3.0;   // extinction per km at density 1 (issue 121: thin, wispy clouds, the owner's pick 2026-12-16)
	for (int i = 0; i < 64; i++)
	{
		if (float(i) >= steps || trans < 0.02)
			break;
		float t = t0 + (float(i) + 0.5) * dt;
		vec3 p = dir * t;
		p.y = p.y + kViewH;
		float d = sky_cloud_density(p, look);
		if (d <= 0.0)
			continue;
		// light march towards the sun: 4 steps, longer each
		float od = 0.0, lt = 0.0, ls = 0.08;
		for (int j = 0; j < 4; j++)
		{
			lt = lt + ls;
			od = od + sky_cloud_density(p + sunDir * lt, look) * ls;
			ls = ls * 2.0;
		}
		float beer = exp(-sigma * od), powder = 1.0 - exp(-2.0 * sigma * od - 0.3);
		float hf = clamp((p.y - look.base) / max(look.top - look.base, 0.05), 0.0, 1.0);
		vec3 lit = sunLight * (beer * mix(1.0, powder, 0.5) * phase) + ambient * mix(0.35, 1.0, hf);
		float stepT = exp(-sigma * d * dt);
		light = light + lit * (trans * (1.0 - stepT));
		trans = trans * stepT;
	}
	// far clouds fade into the air (aerial perspective)
	float fade = exp(-t0 / 45.0);
	return vec4(light.x * fade, light.y * fade, light.z * fade, mix(1.0, trans, fade));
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
vec2 sky_dome_texcoord(vec3 dUp)
{
	float bent = sqrt(max(dUp.y, 0.0));
	float across = sqrt(max(1.0 - bent * bent, 0.0)) / sqrt(max(dUp.x * dUp.x + dUp.z * dUp.z, 1e-12));
	vec2 uv = sky_panorama_uv(vec3(dUp.x * across, bent, dUp.z * across));
	return vec2(uv.x, 1.0 - uv.y);
}

// the whole sky in a direction (up space), without the sun disc: atmosphere and clouds, as a colour; w: how much of the
// sky behind the clouds shows (for the sun disc and the stars)
vec4 sky_colour(vec3 dir, vec3 sunDir, SkyLook look, float cloudSteps)
{
	float mu = dir.y, muS = sunDir.y, nu = dot(dir, sunDir);
	vec3 rad = sky_atmosphere(max(mu, 0.0), muS, nu, look.haze);
	vec3 sunLight = sky_sun_colour(muS, look.haze) * mix(1.0, 0.15, clamp(-muS * 6.0, 0.0, 1.0));
	// the clouds' ambient light: the sky overhead (radiance)
	vec3 amb = sky_atmosphere(1.0, muS, muS, look.haze) * 4.0 * kSkyPi * 1.2;
	vec4 cl = cloudSteps > 0.0 ? sky_clouds(dir, sunDir, sunLight, amb, look, cloudSteps) : vec4(0.0, 0.0, 0.0, 1.0);
	// cloud light as radiance: sunlight 1 spread over the sphere
	vec3 cloudRad = vec3(cl.x, cl.y, cl.z) * (2.6 / (4.0 * kSkyPi));   // tuned (issue 121): white cumulus by day
	vec3 c = sky_tone(rad * cl.w + cloudRad, look);
	return vec4(c.x, c.y, c.z, cl.w);
}

// the five looks (issue 121 step 1): 0 day, 1 overcast, 2 dusk, 3 dawn, 4 night
SkyLook sky_look(float kind)
{
	SkyLook l;
	l.haze = 1.0; l.cover = 0.42; l.base = 1.6; l.top = 3.8; l.density = 2.0; l.grey = 0.0; l.exposure = 1.0; l.night = 0.0;
	if (kind > 0.5 && kind < 1.5)        // overcast: low, thick, grey
	{
		l.haze = 2.5; l.cover = 0.88; l.base = 1.0; l.top = 3.2; l.density = 3.0; l.grey = 0.55; l.exposure = 0.8;
	}
	else if (kind > 1.5 && kind < 3.5)   // dusk, dawn: thin, high, lit from below
	{
		l.haze = kind < 2.5 ? 1.6 : 1.3; l.cover = 0.32; l.base = 3.0; l.top = 4.4; l.density = 1.2;
	}
	else if (kind > 3.5)                 // night: the moon's light
	{
		l.cover = 0.38; l.night = 1.0; l.exposure = 1.0;
	}
	return l;
}
