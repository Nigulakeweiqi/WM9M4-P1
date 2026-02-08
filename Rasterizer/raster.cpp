#include <iostream>
#define _USE_MATH_DEFINES
#include <cmath>
#include "GamesEngineeringBase.h" // Include the GamesEngineeringBase header
#include <algorithm>
#include <chrono>
#include <cmath>
#include "matrix.h"
#include "colour.h"
#include "mesh.h"
#include "zbuffer.h"
#include "renderer.h"
#include "RNG.h"
#include "light.h"
#include "triangle.h"

#include <thread>
#include <vector>
#include "Timing.h"
#include "RenderPool.h"

// Main rendering function that processes a mesh, transforms its vertices, applies lighting, and draws triangles on the canvas.
// Input Variables:
// - renderer: The Renderer object used for drawing.
// - mesh: Pointer to the Mesh object containing vertices and triangles to render.
// - camera: Matrix representing the camera's transformation.
// - L: Light object representing the lighting parameters.
void render(Renderer& renderer, Mesh* mesh, matrix& camera, Light& L, int clipY0, int clipY1) {
    // Combine perspective, camera, and world transformations for the mesh
    matrix p = renderer.perspective * camera * mesh->world;
    //
    const float W = static_cast<float>(renderer.canvas.getWidth());
    const float H = static_cast<float>(renderer.canvas.getHeight());
    const float sx = 0.5f * W;
    const float sy = 0.5f * H;
    //

    // Iterate through all triangles in the mesh
    for (triIndices& ind : mesh->triangles) {
        Vertex t[3]; // Temporary array to store transformed triangle vertices

        // Transform each vertex of the triangle
        for (unsigned int i = 0; i < 3; i++) {
            t[i].p = p * mesh->vertices[ind.v[i]].p; // Apply transformations
            t[i].p.divideW(); // Perspective division to normalize coordinates

            // Transform normals into world space for accurate lighting
            // no need for perspective correction as no shearing or non-uniform scaling
            t[i].normal = mesh->world * mesh->vertices[ind.v[i]].normal; 
            //t[i].normal.normalise();

            // Map normalized device coordinates to screen space
            // Invert y-axis
            t[i].p[0] = (t[i].p[0] + 1.f) * sx;
            t[i].p[1] = (1.f - t[i].p[1]) * sy;

            // Copy vertex colours
            t[i].rgb = mesh->vertices[ind.v[i]].rgb;
        }

        // Clip triangles with Z-values outside [-1, 1]
        //if (fabs(t[0].p[2]) > 1.0f || fabs(t[1].p[2]) > 1.0f || fabs(t[2].p[2]) > 1.0f) continue;
        if (t[0].p[2] < -1.f || t[0].p[2] > 1.f ||
            t[1].p[2] < -1.f || t[1].p[2] > 1.f ||
            t[2].p[2] < -1.f || t[2].p[2] > 1.f) continue;
        //

        // Back-face culling
        float ax = t[1].p[0] - t[0].p[0];
        float ay = t[1].p[1] - t[0].p[1];
        float bx = t[2].p[0] - t[0].p[0];
        float by = t[2].p[1] - t[0].p[1];
        float area2 = ax * by - ay * bx;
        // 
        if (area2 <= 0.f) continue;
        //

        // Create a triangle object and render it
        triangle tri(t[0], t[1], t[2]);
        tri.draw(renderer, L, mesh->ka, mesh->kd, clipY0, clipY1);
    }
}

// Utility function to generate a random rotation matrix
// No input variables
matrix makeRandomRotation() {
    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();
    unsigned int r = rng.getRandomInt(0, 3);

    switch (r) {
    case 0: return matrix::makeRotateX(rng.getRandomFloat(0.f, 2.0f * M_PI));
    case 1: return matrix::makeRotateY(rng.getRandomFloat(0.f, 2.0f * M_PI));
    case 2: return matrix::makeRotateZ(rng.getRandomFloat(0.f, 2.0f * M_PI));
    default: return matrix::makeIdentity();
    }
}

// Function to render a scene with multiple objects and dynamic transformations
// No input variables
void scene1() {
    Renderer renderer;
    matrix camera;
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };

    bool running = true;

    std::vector<Mesh*> scene;

    // Create a scene of 40 cubes with random rotations
    for (unsigned int i = 0; i < 20; i++) {
        Mesh* m = new Mesh();
        *m = Mesh::makeCube(1.f);
        m->world = matrix::makeTranslation(-2.0f, 0.0f, (-3 * static_cast<float>(i))) * makeRandomRotation();
        scene.push_back(m);
        m = new Mesh();
        *m = Mesh::makeCube(1.f);
        m->world = matrix::makeTranslation(2.0f, 0.0f, (-3 * static_cast<float>(i))) * makeRandomRotation();
        scene.push_back(m);
    }

    float zoffset = 8.0f; // Initial camera Z-offset
    float step = -0.1f;  // Step size for camera movement
    const int numThreads = 10;
    RenderPool pool(numThreads, renderer.canvas.getHeight(), &render);
    // Frame work£¨check + clear + run + present£©
    auto runFrame = [&]() -> double {
        //double fullMs = getTime([&] {
            renderer.canvas.checkInput();
            renderer.clear();

            camera = matrix::makeTranslation(0, 0, -zoffset); // Update camera position

            // Rotate the first two cubes in the scene
            scene[0]->world = scene[0]->world * matrix::makeRotateXYZ(0.1f, 0.1f, 0.0f);
            scene[1]->world = scene[1]->world * matrix::makeRotateXYZ(0.0f, 0.1f, 0.2f);

            // Camera moving
            zoffset += step;
            if (zoffset < -60.f || zoffset > 8.f) step *= -1.f;
            double renderMs = getTime([&] {
                pool.run(renderer, scene, camera, L);
                });
            renderer.present();
            //});
        return renderMs;
    };
    // benchmarkFrames
    auto stats = measureFramesTime(200, 3000, runFrame);
    stats.print("Scene1");
    std::cout << "Scene1 benchmark done. Press ESC to exit.\n";
    // Keep the window running
    while (true) {
        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;
        runFrame();
    }

    for (auto& m : scene)
        delete m;
}

// Scene with a grid of cubes and a moving sphere
// No input variables
void scene2() {
    Renderer renderer;
    matrix camera = matrix::makeIdentity();
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };

    std::vector<Mesh*> scene;

    struct rRot { float x; float y; float z; }; // Structure to store random rotation parameters
    std::vector<rRot> rotations;

    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();

    // Create a grid of cubes with random rotations
    for (unsigned int y = 0; y < 6; y++) {
        for (unsigned int x = 0; x < 8; x++) {
            Mesh* m = new Mesh();
            *m = Mesh::makeCube(1.f);
            scene.push_back(m);
            m->world = matrix::makeTranslation(-7.0f + (static_cast<float>(x) * 2.f), 5.0f - (static_cast<float>(y) * 2.f), -8.f);
            rRot r{ rng.getRandomFloat(-.1f, .1f), rng.getRandomFloat(-.1f, .1f), rng.getRandomFloat(-.1f, .1f) };
            rotations.push_back(r);
        }
    }

    // Create a sphere and add it to the scene
    Mesh* sphere = new Mesh();
    *sphere = Mesh::makeSphere(1.0f, 10, 20);
    scene.push_back(sphere);
    float sphereOffset = -6.f;
    float sphereStep = 0.1f;
    sphere->world = matrix::makeTranslation(sphereOffset, 0.f, -6.f);

    const int numThreads = 11;
    RenderPool pool(numThreads, renderer.canvas.getHeight(), &render);
    auto runFrame = [&]() -> double {
        //double fullMs = getTime([&] {
            renderer.canvas.checkInput();
            renderer.clear();

            // Rotate each cube in the grid
            for (unsigned int i = 0; i < rotations.size(); i++)
                scene[i]->world = scene[i]->world * matrix::makeRotateXYZ(rotations[i].x, rotations[i].y, rotations[i].z);

            // Move the sphere back and forth
            sphereOffset += sphereStep;
            sphere->world = matrix::makeTranslation(sphereOffset, 0.f, -6.f);
            if (sphereOffset > 6.0f || sphereOffset < -6.0f) sphereStep *= -1.f;
            double renderMs = getTime([&] {
                pool.run(renderer, scene, camera, L);
                });
            renderer.present();
            //});
        return renderMs;
    };
    // benchmarkFrames
    auto stats = measureFramesTime( /*warmup=*/200, /*sample=*/3000, runFrame);
    stats.print("Scene2");
    std::cout << "Scene2 benchmark done. Press ESC to exit.\n";
    // Keep the window running
    while (true) {
        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;
        runFrame();
    }

    for (auto& m : scene) delete m;
}

void scene3() {
    Renderer renderer;
    matrix camera = matrix::makeIdentity();
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };
    std::vector<Mesh*> scene;
    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();
    // ===== Scene3: Top-heavy workload =====
    // Upper screen(y > 0) displays a large number of shapes. Lower screen(y < 0) displays small.
    const int topLayers = 20;
    const int topPerLayer = 10;
    const int bottomLayers = 3;     
    const int bottomPerLayer = 1;
    const float zStart = -3.0f;
    const float zStep = -0.25f;
    auto addCube = [&](float x, float y, float z) {
        Mesh* m = new Mesh();
        *m = Mesh::makeCube(1.f);
        scene.push_back(m);
        float rx = rng.getRandomFloat(-0.05f, 0.05f);
        float ry = rng.getRandomFloat(-0.05f, 0.05f);
        float rz = rng.getRandomFloat(-0.05f, 0.05f);
        m->world = matrix::makeTranslation(x, y, z) * matrix::makeRotateXYZ(rx, ry, rz);
        };
    // More in upper screen£ºy [0.2, 5.5]
    for (int k = 0; k < topLayers; ++k) {
        float z = zStart + k * zStep;
        for (int i = 0; i < topPerLayer; ++i) {
            float x = rng.getRandomFloat(-3.0f, 3.0f);
            float y = rng.getRandomFloat(0.2f, 5.5f);   // Upper screen
            addCube(x, y, z);
        }
    }
    // Less in lower screen£ºy [-5.5, -0.2]
    for (int k = 0; k < bottomLayers; ++k) {
        float z = zStart + (topLayers + k) * zStep;
        for (int i = 0; i < bottomPerLayer; ++i) {
            float x = rng.getRandomFloat(-3.0f, 3.0f);
            float y = rng.getRandomFloat(-5.5f, -0.2f); // Lower screen
            addCube(x, y, z);
        }
    }
    // Manually input the number of threads
    int numThreads = 11;
    std::cout << "Enter thread count (1-11): ";
    std::cin >> numThreads;
    if (numThreads < 1) numThreads = 1;
    if (numThreads > 11) numThreads = 11;
    std::cout << "Using threads: " << numThreads << "\n";
    RenderPool pool(numThreads, renderer.canvas.getHeight(), &render);
    // Slight camera movement
    float camZ = 0.0f;
    float camStep = 0.02f;
    auto runFrame = [&]() -> double {
        //double fullMs = getTime([&] {
            renderer.canvas.checkInput();
            renderer.clear();

            camZ += camStep;
            if (camZ > 0.6f || camZ < -0.6f) camStep *= -1.f;
            camera = matrix::makeTranslation(0.f, 0.f, camZ);

            double renderMs = getTime([&] {
                pool.run(renderer, scene, camera, L);
                });
            renderer.present();
            //});
        return renderMs;
        };
    // benchmarkFrames
    auto stats = measureFramesTime(/*warmup=*/200, /*sample=*/3000, runFrame);
    stats.print("Scene3");
    std::cout << "Scene3 benchmark done. Press ESC to exit.\n";
    while (true) {
        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;
        runFrame();
    }

    for (auto& m : scene) delete m;
}

// Entry point of the application
// No input variables
int main() {
    // Uncomment the desired scene function to run
    //scene1();
    scene2(); 
    //scene3();

    return 0;
}