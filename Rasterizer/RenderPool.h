#pragma once
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <algorithm> // std::min

#include "renderer.h"
#include "mesh.h"
#include "matrix.h"
#include "light.h"

// void render(Renderer& renderer, Mesh* mesh, matrix& camera, Light& L, int clipY0, int clipY1);
using RenderFunc = void(*)(Renderer&, Mesh*, matrix&, Light&, int, int);

class RenderPool {
public:
    RenderPool(int numThreads, int height, RenderFunc renderFunc)
        : n(numThreads), H(height), fn(renderFunc) {
        if (n < 1) n = 1;
        band = (H + n - 1) / n;

        workers.reserve(n);
        for (int tid = 0; tid < n; ++tid) {
            workers.emplace_back([this, tid] { workerMain(tid); });
        }
    }
    void run(Renderer& renderer, std::vector<Mesh*>& scene, matrix& camera, Light& light) {
        std::unique_lock<std::mutex> lock(m);

        // Frame data
        r = &renderer;
        sc = &scene;
        cam = &camera;
        L = &light;

        working = n;
        hasWork = true;
        ++frameId;               
        cvStart.notify_all();

        // Wait until all threads have completed.
        cvDone.wait(lock, [&] { return working == 0; });
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
            cvStart.notify_all();
        }
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
    }
    ~RenderPool() {
        shutdown();
    }
private:
    int n = 0;
    int H = 0;
    int band = 0;
    RenderFunc fn = nullptr;
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cvStart, cvDone;
    bool stop = false;
    bool hasWork = false;
    int working = 0;
    unsigned long long frameId = 0;
    // 
    Renderer* r = nullptr;
    std::vector<Mesh*>* sc = nullptr;
    matrix* cam = nullptr;
    Light* L = nullptr;

    void workerMain(int tid) {
        const int clipY0 = tid * band;
        const int clipY1 = std::min(H, (tid + 1) * band);
        std::unique_lock<std::mutex> lock(m);
        unsigned long long myFrame = frameId;

        while (!stop) {
            cvStart.wait(lock, [&] { return stop || (hasWork && frameId != myFrame); });
            if (stop) break;
            // Record the frame ID to prevent the same frame from being executed repeatedly.
            myFrame = frameId;
            // Obtain the parameters of this frame
            Renderer* rr = r;
            auto* scene = sc;
            matrix* cc = cam;
            Light* ll = L;

            lock.unlock();
            // Rendering: Each thread only draws its own y section.
            for (auto* mesh : *scene) {
                fn(*rr, mesh, *cc, *ll, clipY0, clipY1);
            }
            lock.lock();
            if (--working == 0) {
                hasWork = false;
                cvDone.notify_one();
            }
        }
    }
};