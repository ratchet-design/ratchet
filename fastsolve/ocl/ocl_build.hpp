// What the four device modules share when they load their programs.
#pragma once
#include "helper.hpp"
#include <atomic>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <climits>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

namespace fs {
// OpenCL.dll is loaded with the first call of it (CMakeLists.txt), and where it is missing that call would end the program: to be asked before
inline bool has_opencl()
{
#ifdef _WIN32
    static const bool there = LoadLibraryA("OpenCL.dll") != nullptr;
    return there;
#else
    return true;
#endif
}

// The folder of the running program: the kernels and the built programs are looked for beside it
inline std::string exe_dir()
{
    std::string s;
#ifdef _WIN32
    char b[1024];
    s.assign(b, GetModuleFileNameA(nullptr, b, sizeof b));
    for (char &c : s) if (c == '\\') c = '/';
#else
    char b[PATH_MAX];
#ifdef __APPLE__
    uint32_t n = sizeof b;
    if (_NSGetExecutablePath(b, &n) == 0) s = b;
#else
    const ssize_t n = readlink("/proc/self/exe", b, sizeof b);
    if (n > 0) s.assign(b, (size_t)n);
#endif
    std::error_code ec; // a link to the program: the kernels are where the program is
    if (!s.empty()) { const auto c = std::filesystem::canonical(s, ec); if (!ec) s = c.string(); }
#endif
    const size_t k = s.rfind('/');
    return k == std::string::npos ? "." : s.substr(0, k);
}

// The folder of a kernel file: kernels/ beside the program (installed), or the folders of the source when it runs from its build folder
inline std::string kernel_dir(const std::string &file)
{
    const std::string ed = exe_dir();
    std::error_code ec;
    for (const char *d : {"/kernels", "/../kernels", "/../../gpu/kernels"})
        if (std::filesystem::exists(ed + d + "/" + file, ec)) return ed + d;
    return ed + "/kernels"; // it is missing: the message then names this folder
}

// A built program for the next start, under its name at once: another process never reads half of it, and one that is stopped leaves no
// broken file there
inline void keep_binary(const std::string &path, const std::vector<unsigned char> &bin)
{
    static std::atomic<unsigned> n{0};
    const std::string tmp = path + "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "." + std::to_string(n++) + ".tmp";
    std::error_code ec;
    bool good = false;
    {
        std::ofstream f(tmp, std::ios::binary);
        good = (bool)f.write((const char *)bin.data(), (std::streamsize)bin.size()) && (bool)f.flush();
    }
    if (good) std::filesystem::rename(tmp, path, ec);
    if (!good || ec) std::filesystem::remove(tmp, ec);
}

// All of them at the same time; the first error is thrown when every one has ended
inline void at_once(const std::vector<std::function<void()>> &job)
{
    std::vector<std::exception_ptr> err(job.size());
    std::vector<Helper> th;
    const auto one = [&](size_t i) { try { job[i](); } catch (...) { err[i] = std::current_exception(); } };
    for (size_t i = 1; i < job.size(); i++) th.emplace_back([&one, i] { one(i); });
    if (!job.empty()) one(0);
    for (Helper &t : th) t.join();
    for (const std::exception_ptr &e : err) if (e) std::rethrow_exception(e);
}
} // namespace fs
