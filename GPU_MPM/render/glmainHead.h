#pragma once

// Globals are "inline" (C++17 inline variables) so this header can be included
// from multiple translation units without multiple-definition link errors.

inline float window_width = 1080;
inline float window_height = 1080;

inline float xRot = 0.0f;
inline float yRot = 90.f;
inline float xTrans = 0;
inline float yTrans = 0;
inline float zTrans = 1.2;

inline int ox;
inline int oy;
inline int buttonState;
inline float xRotLength = 0.0f;
inline float yRotLength = 0.0f;

struct mFloat3 {
	float x, y, z;
};

inline mFloat3 real_world_origin;
inline mFloat3 real_world_side;
inline mFloat3 sim_ratio;

inline float world_width;
inline float world_height;
inline float world_length;

struct Vector4DF {
	float x, y, z, w;

	// Constructors
	Vector4DF() { x = 0; y = 0; z = 0; w = 0; }
	Vector4DF(const float xa, const float ya, const float za, const float wa) { x = xa; y = ya; z = za; w = wa; }

	Vector4DF &Set(const float xa, const float ya, const float za) { x = xa; y = ya; z = za; w = 1; return *this; }
	Vector4DF &Set(const float xa, const float ya, const float za, const float wa) { x = xa; y = ya; z = za; w = wa; return *this; }

	// Slow operations - require temporary variables
	Vector4DF operator+ (const int op) { return Vector4DF(x + float(op), y + float(op), z + float(op), w + float(op)); }
	Vector4DF operator+ (const float op) { return Vector4DF(x + op, y + op, z + op, w*op); }
	Vector4DF operator+ (const Vector4DF &op) { return Vector4DF(x + op.x, y + op.y, z + op.z, w + op.w); }
	Vector4DF operator- (const int op) { return Vector4DF(x - float(op), y - float(op), z - float(op), w - float(op)); }
	Vector4DF operator- (const float op) { return Vector4DF(x - op, y - op, z - op, w*op); }
	Vector4DF operator- (const Vector4DF &op) { return Vector4DF(x - op.x, y - op.y, z - op.z, w - op.w); }
	Vector4DF operator* (const int op) { return Vector4DF(x*float(op), y*float(op), z*float(op), w*float(op)); }
	Vector4DF operator* (const float op) { return Vector4DF(x*op, y*op, z*op, w*op); }
	Vector4DF operator* (const Vector4DF &op) { return Vector4DF(x*op.x, y*op.y, z*op.z, w*op.w); }
	// --

	Vector4DF& Clamp(float xc, float yc, float zc, float wc)
	{
		x = (x > xc) ? xc : x;
		y = (y > yc) ? yc : y;
		z = (z > zc) ? zc : z;
		w = (w > wc) ? wc : w;
		return *this;
	}

	float &X(void) { return x; }
	float &Y(void) { return y; }
	float &Z(void) { return z; }
	float &W(void) { return w; }
	const float &X(void) const { return x; }
	const float &Y(void) const { return y; }
	const float &Z(void) const { return z; }
	const float &W(void) const { return w; }
	float *Data(void) { return &x; }
};


