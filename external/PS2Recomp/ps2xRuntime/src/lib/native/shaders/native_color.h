// Issue 148 (float pictures in linear light): the PS2's colours are display-encoded (sRGB-like); the pictures hold
// linear light, 1.0 = the PS2's white (255). Exact sRGB curves (a k/255 value survives encode(decode()) through
// half floats); values above 1 are extended (HDR), below 0 clamped.
#ifndef NATIVE_COLOR_H
#define NATIVE_COLOR_H
vec3 srgb_decode(vec3 c)
{
	c = max(c, vec3(0.0));
	return mix(c * (1.0 / 12.92), pow((c + 0.055) * (1.0 / 1.055), vec3(2.4)), greaterThan(c, vec3(0.04045)));
}
vec3 srgb_encode(vec3 c)
{
	c = max(c, vec3(0.0));
	return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}
#endif
