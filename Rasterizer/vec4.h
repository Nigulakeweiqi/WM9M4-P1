#pragma once

#include <iostream>
#include <cmath>
#if defined(__AVX2__)
#pragma message("AVX2 path enabled")
#include <immintrin.h>
#endif

// The `vec4` class represents a 4D vector and provides operations such as scaling, addition, subtraction, 
// normalization, and vector products (dot and cross).
class vec4 {
    union {
        struct {
            float x, y, z, w; // Components of the vector
        };
        float v[4];           // Array representation of the vector components
    };

public:
    // Constructor to initialize the vector with specified values.
    // Default values: x = 0, y = 0, z = 0, w = 1.
    // Input Variables:
    // - _x: X component of the vector
    // - _y: Y component of the vector
    // - _z: Z component of the vector
    // - _w: W component of the vector (default is 1.0)
    vec4(float _x = 0.f, float _y = 0.f, float _z = 0.f, float _w = 1.f)
        : x(_x), y(_y), z(_z), w(_w) {}

    // Displays the components of the vector in a readable format.
    void display() {
        std::cout << x << '\t' << y << '\t' << z << '\t' << w << std::endl;
    }

    // Scales the vector by a scalar value.
    // Input Variables:
    // - scalar: Value to scale the vector by
    // Returns a new scaled `vec4`.
    vec4 operator*(float scalar) const {
        return { x * scalar, y * scalar, z * scalar, w * scalar };
    }

    // Divides the vector by its W component and sets W to 1.
    // Useful for normalizing the W component after transformations.
    void divideW() {
        x /= w;
        y /= w;
        z /= w;
        w = 1.f;
    }

    // Accesses a vector component by index.
    // Input Variables:
    // - index: Index of the component (0 for x, 1 for y, 2 for z, 3 for w)
    // Returns a reference to the specified component.
    float& operator[](const unsigned int index) {
        return v[index];
    }

    // Accesses a vector component by index (const version).
    // Input Variables:
    // - index: Index of the component (0 for x, 1 for y, 2 for z, 3 for w)
    // Returns the specified component value.
    float operator[](const unsigned int index) const {
        return v[index];
    }

    // Subtracts another vector from this vector.
    // Input Variables:
    // - other: The vector to subtract
    // Returns a new `vec4` resulting from the subtraction.
    vec4 operator-(const vec4& other) const {
        return vec4(x - other.x, y - other.y, z - other.z, 0.0f);
    }

    // Adds another vector to this vector.
    // Input Variables:
    // - other: The vector to add
    // Returns a new `vec4` resulting from the addition.
    vec4 operator+(const vec4& other) const {
        return vec4(x + other.x, y + other.y, z + other.z, 0.0f);
    }

    // Computes the cross product of two vectors.
    // Input Variables:
    // - v1: The first vector
    // - v2: The second vector
    // Returns a new `vec4` representing the cross product.
    static vec4 cross(const vec4& v1, const vec4& v2) {
        return vec4(
            v1.y * v2.z - v1.z * v2.y,
            v1.z * v2.x - v1.x * v2.z,
            v1.x * v2.y - v1.y * v2.x,
            0.0f // The W component is set to 0 for cross products
        );
    }

    // Computes the dot product of two vectors.
    // Input Variables:
    // - v1: The first vector
    // - v2: The second vector
    // Returns the dot product as a float.
    static float dot(const vec4& v1, const vec4& v2) {
        //return (v1.x * v2.x) + (v1.y * v2.y) + (v1.z * v2.z);
#if defined(__AVX2__)
        __m128 va = _mm_loadu_ps(v1.v);
        __m128 vb = _mm_loadu_ps(v2.v);

        // mask xyz, w = 0
        const __m128 maskXYZ = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
        va = _mm_and_ps(va, maskXYZ);
        vb = _mm_and_ps(vb, maskXYZ);

        __m128 mul = _mm_mul_ps(va, vb);

        // horizontal sum: x+y+z (w is 0)
        __m128 shuf = _mm_movehdup_ps(mul);   // (y y w w)
        __m128 sums = _mm_add_ps(mul, shuf);  // (x+y, y+y, z+w, w+w)
        shuf = _mm_movehl_ps(shuf, sums);     // (z+w, w+w, ?, ?)
        sums = _mm_add_ss(sums, shuf);        // (x+y+z+w, ...)
        return _mm_cvtss_f32(sums);
#else
        return (v1.x * v2.x) + (v1.y * v2.y) + (v1.z * v2.z);
#endif
    }

    // Normalizes the vector to make its length equal to 1.
    // This operation does not affect the W component.
    void normalise() {
        /*float length = std::sqrt(x * x + y * y + z * z);
        x /= length;
        y /= length;
        z /= length;*/
#if defined(__AVX2__)
        __m128 vec = _mm_loadu_ps(v);

        // keep xyz, ignore w for length
        const __m128 maskXYZ = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
        __m128 xyz = _mm_and_ps(vec, maskXYZ);

        __m128 mul = _mm_mul_ps(xyz, xyz);

        // len2 = x^2 + y^2 + z^2 (w is 0)
        __m128 shuf = _mm_movehdup_ps(mul);
        __m128 sums = _mm_add_ps(mul, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        float len2 = _mm_cvtss_f32(sums);

        if (len2 > 0.0f) {
            float invLen = 1.0f / std::sqrt(len2);
            __m128 inv = _mm_set1_ps(invLen);
            xyz = _mm_mul_ps(xyz, inv);

            // restore original w
            __m128 wpart = _mm_andnot_ps(maskXYZ, vec);
            __m128 out = _mm_or_ps(xyz, wpart);

            _mm_storeu_ps(v, out);
        }
#else
        float length = std::sqrt(x * x + y * y + z * z);
        if (length > 0.0f) {
            x /= length;
            y /= length;
            z /= length;
        }
#endif
    }


    static float length2_xyz(const vec4& a) {
#if defined(__AVX2__)
        __m128 m = _mm_loadu_ps(a.v);
        const __m128 maskXYZ = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
        m = _mm_and_ps(m, maskXYZ);
        __m128 mul = _mm_mul_ps(m, m);
        __m128 shuf = _mm_movehdup_ps(mul);
        __m128 sums = _mm_add_ps(mul, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
#else
        return a.x * a.x + a.y * a.y + a.z * a.z;
#endif
    }
};
