#pragma once

// Lamina's GPU clock locks (a card's `clocks=MIN-MAX/MEM`, --clocks-hold): the graphics (and memory) clocks of a GPU are
// locked through NVML while the server generates and released a few seconds after the last request, so that a GPU that
// the driver clocks down between short bursts of work answers in time. Needs administrator rights (root on Linux); without
// them, or without NVML, the server says so once and goes on. An engine ended by force leaves the lock on
// (`nvidia-smi -rgc -rmc` ends it).

#include "log.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

#if defined(_WIN32)
#   define WIN32_LEAN_AND_MEAN
#   include <windows.h>
#else
#   include <dlfcn.h>
#endif

class server_gpu_clocks {
public:
    server_gpu_clocks() = default;
    ~server_gpu_clocks() { stop(); }

    // spec: "MIN-MAX" or "MIN-MAX/MEM" in MHz (MEM 0: the driver's); device: the card's NVML index
    bool start(const std::string & spec, int device, double hold_s) {
        unsigned min_mhz = 0;
        unsigned max_mhz = 0;
        unsigned mem_mhz = 0;
        const int n = std::sscanf(spec.c_str(), "%u-%u/%u", &min_mhz, &max_mhz, &mem_mhz);
        if (n < 2 || min_mhz == 0 || max_mhz < min_mhz) {
            LOG_WRN("--gpu-clocks '%s': expected MIN-MAX or MIN-MAX/MEM in MHz, ignored\n", spec.c_str());
            return false;
        }

        if (!load()) {
            LOG_WRN("%s", "--gpu-clocks: NVML (libnvidia-ml) not found, the clocks stay the driver's\n");
            return false;
        }

        if (nvml_init() != 0 || nvml_get_handle((unsigned) device, &dev) != 0) {
            LOG_WRN("--gpu-clocks: no NVML device %d, the clocks stay the driver's\n", device);
            return false;
        }

        this->min_mhz = min_mhz;
        this->max_mhz = max_mhz;
        this->mem_mhz = n >= 3 ? mem_mhz : 0;
        this->hold    = std::chrono::milliseconds((int64_t) (hold_s*1000.0));

        // try it once, so that a missing permission is told at the start and not at the first request
        if (!lock()) {
            return false;
        }
        unlock();

        running = true;
        thread  = std::thread([this]() { loop(); });
        LOG_INF("GPU %d: clocks locked to %u-%u MHz%s while generating, released %.1f s after the last request\n", device, min_mhz, max_mhz,
                this->mem_mhz ? (" (memory " + std::to_string(this->mem_mhz) + " MHz)").c_str() : "", hold_s);
        return true;
    }

    // a request is running: lock now if not locked, and keep the lock for `hold` more
    void touch() {
        if (!running) {
            return;
        }
        last_use.store(now_ms(), std::memory_order_relaxed);
        if (!locked.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(mtx);
            if (!locked.load()) {
                lock();
            }
            cv.notify_all();
        }
    }

    void stop() {
        if (running) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                running = false;
            }
            cv.notify_all();
            if (thread.joinable()) {
                thread.join();
            }
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (locked.load()) {
            unlock();
        }
    }

private:
    using fn_init   = int (*)();
    using fn_handle = int (*)(unsigned, void **);
    using fn_lock   = int (*)(void *, unsigned, unsigned);
    using fn_reset  = int (*)(void *);

    fn_init   nvml_init       = nullptr;
    fn_handle nvml_get_handle = nullptr;
    fn_lock   nvml_lock_gpu   = nullptr;
    fn_reset  nvml_reset_gpu  = nullptr;
    fn_lock   nvml_lock_mem   = nullptr;
    fn_reset  nvml_reset_mem  = nullptr;

    void *   dev     = nullptr;
    unsigned min_mhz = 0;
    unsigned max_mhz = 0;
    unsigned mem_mhz = 0;

    std::chrono::milliseconds hold{5000};
    std::atomic<int64_t> last_use{0};
    std::atomic<bool>    locked{false};
    bool running = false;
    bool warned  = false;

    std::mutex mtx;
    std::condition_variable cv;
    std::thread thread;

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool load() {
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("nvml.dll");
        auto sym = [&](const char * name) { return h ? (void *) GetProcAddress(h, name) : nullptr; };
#else
        void * h = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        auto sym = [&](const char * name) { return h ? dlsym(h, name) : nullptr; };
#endif
        nvml_init       = (fn_init)   sym("nvmlInit_v2");
        nvml_get_handle = (fn_handle) sym("nvmlDeviceGetHandleByIndex_v2");
        nvml_lock_gpu   = (fn_lock)   sym("nvmlDeviceSetGpuLockedClocks");
        nvml_reset_gpu  = (fn_reset)  sym("nvmlDeviceResetGpuLockedClocks");
        nvml_lock_mem   = (fn_lock)   sym("nvmlDeviceSetMemoryLockedClocks");
        nvml_reset_mem  = (fn_reset)  sym("nvmlDeviceResetMemoryLockedClocks");
        return nvml_init && nvml_get_handle && nvml_lock_gpu && nvml_reset_gpu;
    }

    bool lock() {
        const int r = nvml_lock_gpu(dev, min_mhz, max_mhz);
        if (r != 0) {
            if (!warned) {
                warned = true;
                LOG_WRN("--gpu-clocks: NVML refused the lock (error %d: administrator rights are needed, root on Linux), the clocks stay the driver's\n", r);
            }
            return false;
        }
        if (mem_mhz != 0 && nvml_lock_mem) {
            nvml_lock_mem(dev, mem_mhz, mem_mhz);
        }
        locked = true;
        last_use.store(now_ms(), std::memory_order_relaxed);
        return true;
    }

    void unlock() {
        nvml_reset_gpu(dev);
        if (mem_mhz != 0 && nvml_reset_mem) {
            nvml_reset_mem(dev);
        }
        locked = false;
    }

    void loop() {
        std::unique_lock<std::mutex> lk(mtx);
        while (running) {
            if (!locked.load()) {
                cv.wait(lk, [this]() { return !running || locked.load(); });
                continue;
            }
            const int64_t idle = now_ms() - last_use.load(std::memory_order_relaxed);
            if (idle >= hold.count()) {
                unlock();
                continue;
            }
            cv.wait_for(lk, std::chrono::milliseconds(hold.count() - idle + 5));
        }
    }
};
