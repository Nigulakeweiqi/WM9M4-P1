#pragma once

#include "mesh.h"
#include "colour.h"
#include "renderer.h"
#include "light.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Simple support class for a 2D vector
class vec2D {
public:
    float x, y;

    // Default constructor initializes both components to 0
    vec2D() { x = y = 0.f; };

    // Constructor initializes components with given values
    vec2D(float _x, float _y) : x(_x), y(_y) {}

    // Constructor initializes components from a vec4
    vec2D(vec4 v) {
        x = v[0];
        y = v[1];
    }

    // Display the vector components
    void display() { std::cout << x << '\t' << y << std::endl; }

    // Overloaded subtraction operator for vector subtraction
    vec2D operator- (vec2D& v) {
        vec2D q;
        q.x = x - v.x;
        q.y = y - v.y;
        return q;
    }
};

// Class representing a triangle for rendering purposes
class triangle {
    Vertex v[3];       // Vertices of the triangle
    float area;        // Area of the triangle
    colour col[3];     // Colors for each vertex of the triangle
    float invArea; // 1/area //

public:
    // Constructor initializes the triangle with three vertices
    // Input Variables:
    // - v1, v2, v3: Vertices defining the triangle
    triangle(const Vertex& v1, const Vertex& v2, const Vertex& v3) {
        v[0] = v1;
        v[1] = v2;
        v[2] = v3;

        // Calculate the 2D area of the triangle
        vec2D e1 = vec2D(v[1].p - v[0].p);
        vec2D e2 = vec2D(v[2].p - v[0].p);
        area = std::fabs(e1.x * e2.y - e1.y * e2.x);
        invArea = (area > 0.f) ? (1.f / area) : 0.f; //   //
    }
    // getC(v1,v2,p) = (p-v1) Óë (v2-v1) µÄ ¡°q.y*e.x - q.x*e.y¡±
    static inline float edge(float x1, float y1, float x2, float y2, float px, float py) {
        const float ex = x2 - x1;
        const float ey = y2 - y1;
        const float qx = px - x1;
        const float qy = py - y1;
        return qy * ex - qx * ey;
    }
    //

    // Template function to interpolate values using barycentric coordinates
    // Input Variables:
    // - alpha, beta, gamma: Barycentric coordinates
    // - a1, a2, a3: Values to interpolate
    // Returns the interpolated value
    template <typename T>
    T interpolate(float alpha, float beta, float gamma, T a1, T a2, T a3) {
        return (a1 * alpha) + (a2 * beta) + (a3 * gamma);
    }

    // Draw the triangle on the canvas
    // Input Variables:
    // - renderer: Renderer object for drawing
    // - L: Light object for shading calculations
    // - ka, kd: Ambient and diffuse lighting coefficients
    void draw(Renderer& renderer, Light& L, float ka, float kd, int clipY0, int clipY1) {
        vec2D minV, maxV;

        // Get the screen-space bounds of the triangle
        getBoundsWindow(renderer.canvas, minV, maxV);

        // Skip very small triangles
        if (area < 1.f) return;

        // -Pre-computation: Avoid repeating the operation within the inner loop
        // Light normalise
        vec4 lightDir = L.omega_i;
        lightDir.normalise();
        // zbuffer pointer
        float* zptr = renderer.zbuffer.data();
        const int zW = (int)renderer.zbuffer.getWidth();
        // Pre-compute the integer range of the boundary
        const int x0 = (int)minV.x;
        const int y0 = (int)minV.y;
        const int x1 = (int)std::ceil(maxV.x);
        const int y1 = (int)std::ceil(maxV.y);
        // Vertex screen coordinates£¨float£©
        const float xA = v[0].p[0], yA = v[0].p[1];
        const float xB = v[1].p[0], yB = v[1].p[1];
        const float xC = v[2].p[0], yC = v[2].p[1];
        // edge = qy*ex - qx*ey
        // x++: qx+=1 => edge -= ey
        // y++: qy+=1 => edge += ex
        const float exAB = xB - xA, eyAB = yB - yA;
        const float exBC = xC - xB, eyBC = yC - yB;
        const float exCA = xA - xC, eyCA = yA - yC;
        const float dABdx = -eyAB, dABdy = exAB;
        const float dBCdx = -eyBC, dBCdy = exBC;
        const float dCAdx = -eyCA, dCAdy = exCA;
        // Edge function
        float wAB_row = edge(xA, yA, xB, yB, (float)x0, (float)y0);
        float wBC_row = edge(xB, yB, xC, yC, (float)x0, (float)y0);
        float wCA_row = edge(xC, yC, xA, yA, (float)x0, (float)y0);

#if defined(__AVX2__)
        // AVX2 main loop: Processes 8 pixels each time
        const __m256 zero = _mm256_set1_ps(0.0f);
        const __m256 eps = _mm256_set1_ps(0.001f);
        const __m256 invA = _mm256_set1_ps(invArea);
        // lane offset: [0..7]
        const __m256 lane = _mm256_set_ps(7.f, 6.f, 5.f, 4.f, 3.f, 2.f, 1.f, 0.f);

        const __m256 dAB_lane = _mm256_mul_ps(_mm256_set1_ps(dABdx), lane);
        const __m256 dBC_lane = _mm256_mul_ps(_mm256_set1_ps(dBCdx), lane);
        const __m256 dCA_lane = _mm256_mul_ps(_mm256_set1_ps(dCAdx), lane);
        // z
        const float z0 = v[0].p[2], z1 = v[1].p[2], z2 = v[2].p[2];
        const __m256 Z0 = _mm256_set1_ps(z0);
        const __m256 Z1 = _mm256_set1_ps(z1);
        const __m256 Z2 = _mm256_set1_ps(z2);
        // Temporary array
        alignas(32) float aAlpha[8], aBeta[8], aGamma[8], aDepth[8];
#endif
        // Iterate over the bounding box and check each pixel
        int yStart = std::max(y0, clipY0);
        int yEnd = std::min(y1, clipY1);
        // ¡ïRemove the black lines
        int dy = yStart - y0;
        wAB_row += dABdy * (float)dy;
        wBC_row += dBCdy * (float)dy;
        wCA_row += dCAdy * (float)dy;
        for (int y = yStart; y < yEnd; ++y) {
            float wAB = wAB_row;
            float wBC = wBC_row;
            float wCA = wCA_row;
            const int row = y * zW; // cache row offset
#if defined(__AVX2__)
            // Align to 8
            int x = x0;
            int align = (8 - (x & 7)) & 7; // Make x a multiple of 8
            int xEndScale = std::min(x1, x + align);
            for (; x < xEndScale; ++x) {
                if (wAB >= 0.f && wBC >= 0.f && wCA >= 0.f) {
                    //float alpha, beta, gamma;
                    const float alpha = wAB * invArea; // edge(v0,v1)/area
                    const float beta = wBC * invArea; // edge(v1,v2)/area
                    const float gamma = wCA * invArea; // edge(v2,v0)/area

                    // Check if the pixel lies inside the triangle
                    //if (!getCoordinates(vec2D((float)x, (float)y), alpha, beta, gamma))
                    //    continue;
                    // Early-Z£ºdepth then z-test
                    float depth = interpolate(beta, gamma, alpha, v[0].p[2], v[1].p[2], v[2].p[2]);
                    //float& zb = renderer.zbuffer(x, y);
                    //if (!(depth > 0.001f && zb > depth))
                        //continue;
                    float& zb = zptr[row + x];
                    if (depth > 0.001f && zb > depth) {
                            // After z-test: colour/normal/shading
                            colour c = interpolate(beta, gamma, alpha, v[0].rgb, v[1].rgb, v[2].rgb);
                            c.clampColour();
                            vec4 normal = interpolate(beta, gamma, alpha, v[0].normal, v[1].normal, v[2].normal);
                            // Decline sqrt
                            float n2 = vec4::length2_xyz(normal);
                            if (std::abs(n2 - 1.0f) > 1e-3f) {
                                normal.normalise();
                            }
                            float dot = std::max(vec4::dot(lightDir, normal), 0.0f);
                            colour a = (c * kd) * (L.L * dot) + (L.ambient * ka);

                            unsigned char r, g, b;
                            a.toRGB(r, g, b);
                            renderer.canvas.draw(x, y, r, g, b);
                            zb = depth;
                    }
                }
                // x++
                wAB += dABdx;
                wBC += dBCdx;
                wCA += dCAdx;
            }
            //
            for (; x + 7 < x1; x += 8) {
                __m256 wABv = _mm256_add_ps(_mm256_set1_ps(wAB), dAB_lane);
                __m256 wBCv = _mm256_add_ps(_mm256_set1_ps(wBC), dBC_lane);
                __m256 wCAv = _mm256_add_ps(_mm256_set1_ps(wCA), dCA_lane);
                // inside£ºw>=0
                __m256 mAB = _mm256_cmp_ps(wABv, zero, _CMP_GE_OQ);
                __m256 mBC = _mm256_cmp_ps(wBCv, zero, _CMP_GE_OQ);
                __m256 mCA = _mm256_cmp_ps(wCAv, zero, _CMP_GE_OQ);
                __m256 inside = _mm256_and_ps(_mm256_and_ps(mAB, mBC), mCA);

                int insideMask = _mm256_movemask_ps(inside);
                if (insideMask != 0) {
                    // alpha/beta/gamma
                    __m256 alpha = _mm256_mul_ps(wABv, invA);
                    __m256 beta = _mm256_mul_ps(wBCv, invA);
                    __m256 gamma = _mm256_mul_ps(wCAv, invA);
                    // depth = interpolate(beta,gamma,alpha, z0,z1,z2)
                    // => depth = z0*beta + z1*gamma + z2*alpha
                    __m256 depth = _mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(Z0, beta), _mm256_mul_ps(Z1, gamma)),
                        _mm256_mul_ps(Z2, alpha)
                    );
                    // depth > 0.001
                    __m256 mDepth = _mm256_cmp_ps(depth, eps, _CMP_GT_OQ);
                    // zb > depth
                    __m256 zbv = _mm256_loadu_ps(&zptr[row + x]);
                    __m256 mZ = _mm256_cmp_ps(zbv, depth, _CMP_GT_OQ);
                    // combine mask
                    __m256 pass = _mm256_and_ps(inside, _mm256_and_ps(mDepth, mZ));
                    int passMask = _mm256_movemask_ps(pass);
                    if (passMask != 0) {
                        // alpha/beta/gamma/depth
                        _mm256_store_ps(aAlpha, alpha);
                        _mm256_store_ps(aBeta, beta);
                        _mm256_store_ps(aGamma, gamma);
                        _mm256_store_ps(aDepth, depth);
                        while (passMask) {
                            unsigned long laneIdx;
                            _BitScanForward(&laneIdx, (unsigned long)passMask);
                            int px = x + (int)laneIdx;// MSVC BitScanForward

                            float A = aAlpha[laneIdx];
                            float B = aBeta[laneIdx];
                            float G = aGamma[laneIdx];
                            float d = aDepth[laneIdx];
                            //
                            colour c = interpolate(B, G, A, v[0].rgb, v[1].rgb, v[2].rgb);
                            c.clampColour();
                            vec4 normal = interpolate(B, G, A, v[0].normal, v[1].normal, v[2].normal);
                            float n2 = vec4::length2_xyz(normal);
                            if (std::abs(n2 - 1.0f) > 1e-3f) {
                                normal.normalise();
                            }
                            float dot = std::max(vec4::dot(lightDir, normal), 0.0f);
                            colour out = (c * kd) * (L.L * dot) + (L.ambient * ka);

                            unsigned char r, g, b;
                            out.toRGB(r, g, b);
                            renderer.canvas.draw(px, y, r, g, b);
                            zptr[row + px] = d;

                            passMask &= (passMask - 1); // clear lowest set bit
                        }
                    }
                }
                // x += 8
                wAB += dABdx * 8.0f;
                wBC += dBCdx * 8.0f;
                wCA += dCAdx * 8.0f;
            }
            // tail£ºLess than 8
            for (; x < x1; ++x) {
                if (wAB >= 0.f && wBC >= 0.f && wCA >= 0.f) {
                    const float alpha = wAB * invArea;
                    const float beta = wBC * invArea;
                    const float gamma = wCA * invArea;
                    float depth = interpolate(beta, gamma, alpha,
                        v[0].p[2], v[1].p[2], v[2].p[2]);

                    float& zb = zptr[row + x];
                    if (depth > 0.001f && zb > depth) {
                        colour c = interpolate(beta, gamma, alpha, v[0].rgb, v[1].rgb, v[2].rgb);
                        c.clampColour();
                        vec4 normal = interpolate(beta, gamma, alpha, v[0].normal, v[1].normal, v[2].normal);
                        float n2 = vec4::length2_xyz(normal);
                        if (std::abs(n2 - 1.0f) > 1e-3f) {
                            normal.normalise();
                        }
                        float dot = std::max(vec4::dot(lightDir, normal), 0.0f);
                        colour a = (c * kd) * (L.L * dot) + (L.ambient * ka);

                        unsigned char r, g, b;
                        a.toRGB(r, g, b);
                        renderer.canvas.draw(x, y, r, g, b);
                        zb = depth;
                    }
                }
                wAB += dABdx; wBC += dBCdx; wCA += dCAdx;
            }
#else
            // Not AVX2
            for (int x = x0; x < x1; ++x) {
                if (wAB >= 0.f && wBC >= 0.f && wCA >= 0.f) {
                    const float alpha = wAB * invArea;
                    const float beta = wBC * invArea;
                    const float gamma = wCA * invArea;

                    float depth = interpolate(beta, gamma, alpha,
                        v[0].p[2], v[1].p[2], v[2].p[2]);

                    float& zb = zptr[row + x];
                    if (depth > 0.001f && zb > depth) {
                        colour c = interpolate(beta, gamma, alpha, v[0].rgb, v[1].rgb, v[2].rgb);
                        c.clampColour();
                        vec4 normal = interpolate(beta, gamma, alpha, v[0].normal, v[1].normal, v[2].normal);
                        float n2 = vec4::length2_xyz(normal);
                        if (std::abs(n2 - 1.0f) > 1e-3f) {
                            normal.normalise();
                        }
                        float dot = std::max(vec4::dot(lightDir, normal), 0.0f);
                        colour a = (c * kd) * (L.L * dot) + (L.ambient * ka);

                        unsigned char r, g, b;
                        a.toRGB(r, g, b);
                        renderer.canvas.draw(x, y, r, g, b);
                        zb = depth;
                    }
                }
                wAB += dABdx; wBC += dBCdx; wCA += dCAdx;
            }
#endif
            // y++
            wAB_row += dABdy;
            wBC_row += dBCdy;
            wCA_row += dCAdy;
        }
    }

    // Compute the 2D bounds of the triangle
    // Output Variables:
    // - minV, maxV: Minimum and maximum bounds in 2D space
    void getBounds(vec2D& minV, vec2D& maxV) {
        minV = vec2D(v[0].p);
        maxV = vec2D(v[0].p);
        for (unsigned int i = 1; i < 3; i++) {
            minV.x = std::min(minV.x, v[i].p[0]);
            minV.y = std::min(minV.y, v[i].p[1]);
            maxV.x = std::max(maxV.x, v[i].p[0]);
            maxV.y = std::max(maxV.y, v[i].p[1]);
        }
    }

    // Compute the 2D bounds of the triangle, clipped to the canvas
    // Input Variables:
    // - canvas: Reference to the rendering canvas
    // Output Variables:
    // - minV, maxV: Clipped minimum and maximum bounds
    void getBoundsWindow(GamesEngineeringBase::Window& canvas, vec2D& minV, vec2D& maxV) {
        getBounds(minV, maxV);
        minV.x = std::max(minV.x, static_cast<float>(0));
        minV.y = std::max(minV.y, static_cast<float>(0));
        maxV.x = std::min(maxV.x, static_cast<float>(canvas.getWidth()));
        maxV.y = std::min(maxV.y, static_cast<float>(canvas.getHeight()));
    }

    // Debugging utility to display the triangle bounds on the canvas
    // Input Variables:
    // - canvas: Reference to the rendering canvas
    void drawBounds(GamesEngineeringBase::Window& canvas) {
        vec2D minV, maxV;
        getBounds(minV, maxV);

        for (int y = (int)minV.y; y < (int)maxV.y; y++) {
            for (int x = (int)minV.x; x < (int)maxV.x; x++) {
                canvas.draw(x, y, 255, 0, 0);
            }
        }
    }

    // Debugging utility to display the coordinates of the triangle vertices
    void display() {
        for (unsigned int i = 0; i < 3; i++) {
            v[i].p.display();
        }
        std::cout << std::endl;
    }
};
