// The app's call: --job job.json names the deck, the result file and the thread limit (app/CONTRACT.md, "Solvers").
// Exit codes 0 solved, 3 this model is not supported, 1 failed; '@progress <0-100> <words>' and '@reason <sentence>' on
// stdout; the results go to one binary file, written under another name and renamed when it is complete. --serve: main.cpp.
#pragma once
#include "fastsolve.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <type_traits>
#include <vector>

namespace fs {

struct Job {
    bool on = false;
    std::string deck, result;
    std::string factors; // a series: this file holds a stiffness factor per element, new before every solve (series.cpp)
    std::vector<std::string> fields; // what the result file of a static run holds: "must" and "want"; neither: displacement, stress
    std::vector<std::string> must;
    int threads = 0;    // at most this many, 0 = no limit
    double memory_gb = 0; // free when the job began, 0 = unknown
    double held_mb = 0;   // what this process held then
    bool model = false; // the deck is read and the model is built: an error before this means "not supported"

    // job.json is flat and written by the app: the value behind "key":
    static std::string value(const std::string &s, const std::string &key)
    {
        const std::string k = "\"" + key + "\"";
        size_t a = s.find(k);
        if (a == std::string::npos) return "";
        a = s.find_first_not_of(" \t\r\n:", a + k.size());
        if (a == std::string::npos) return "";
        if (s[a] != '"') return s.substr(a, s.find_first_of(",}\r\n", a) - a);
        const size_t b = s.find('"', a + 1);
        return b == std::string::npos ? "" : s.substr(a + 1, b - a - 1);
    }
    // the JSON string whose opening quote is at s[a], with its escapes read, as UTF-8; at: its closing quote
    static std::string unescape(const std::string &s, size_t a, size_t *at = nullptr)
    {
        std::string o;
        uint32_t high = 0;
        for (a = a >= s.size() ? s.size() : a + 1; a < s.size() && s[a] != '"'; a++) {
            if (s[a] != '\\' || a + 1 >= s.size()) { o += s[a]; continue; }
            const char c = s[++a];
            if (c != 'u') { o += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c; continue; }
            uint32_t u = (uint32_t)std::strtoul(s.substr(a + 1, 4).c_str(), nullptr, 16);
            a += 4;
            if (u >= 0xD800 && u < 0xDC00) { high = u; continue; } // the first half of a character beyond U+FFFF
            if (u >= 0xDC00 && u < 0xE000) u = 0x10000 + ((high - 0xD800) << 10) + (u - 0xDC00);
            if (u < 0x80) { o += (char)u; continue; }
            const int more = u < 0x800 ? 1 : u < 0x10000 ? 2 : 3;
            o += (char)((more == 1 ? 0xC0 : more == 2 ? 0xE0 : 0xF0) | (u >> (6 * more)));
            for (int k = more - 1; k >= 0; k--) o += (char)(0x80 | ((u >> (6 * k)) & 0x3F));
        }
        if (at) *at = a;
        return o;
    }
    // the string behind "key": with its escapes read, as UTF-8 (a folder or a file can hold any character, and a
    // Windows path its backslashes as \\)
    static std::string text(const std::string &s, const std::string &key)
    {
        size_t a = s.find("\"" + key + "\"");
        a = a == std::string::npos ? a : s.find('"', s.find(':', a + key.size() + 2));
        return unescape(s, a);
    }
    static std::vector<std::string> list(const std::string &s, const std::string &key) // ["a", "b"] behind "key":
    {
        std::vector<std::string> v;
        size_t a = s.find("\"" + key + "\"");
        a = a == std::string::npos ? a : s.find('[', a + key.size() + 2);
        if (a == std::string::npos) return v;
        for (a++; a < s.size(); a++) { // each string with its escapes read; a ']' inside a name does not end the list
            a = s.find_first_of("\"]", a);
            if (a == std::string::npos || s[a] == ']') break;
            v.push_back(unescape(s, a, &a));
        }
        return v;
    }
    static std::vector<long long> numbers(const std::string &s, const std::string &key) // [1, 2] behind "key":
    {
        std::vector<long long> v;
        size_t a = s.find("\"" + key + "\"");
        a = a == std::string::npos ? a : s.find('[', a + key.size() + 2);
        if (a == std::string::npos) return v;
        const char *p = s.c_str() + a + 1;
        for (char *end; ; p = end + (*end == ',')) {
            const long long x = std::strtoll(p, &end, 10);
            if (end == p) return v;
            v.push_back(x);
        }
    }
    bool wants(const char *field) const { return std::find(fields.begin(), fields.end(), field) != fields.end(); }
    void read(const std::string &path)
    {
        const std::string s = read_file(path);
        if (std::atoi(value(s, "format").c_str()) != 1) fail(path + ": unknown format");
        deck = text(s, "deck");
        result = text(s, "result");
        factors = text(s, "factors");
        threads = std::max(0, std::atoi(value(s, "threads").c_str()));
        memory_gb = std::max(0.0, std::atof(value(s, "memory_gb").c_str()));
        if (deck.empty() || result.empty()) fail(path + ": deck or result is missing");
        fields = must = list(s, "must");
        for (const auto &w : list(s, "want")) fields.push_back(w);
        if (fields.empty()) fields = {"displacement", "stress"};
        on = true;
    }
    double from = 0.0, to = 100.0; // the part of the whole run that this pass is
    mutable int shown = 0;
    void progress(int percent, const char *words) const
    {
        if (!on) return;
        shown = percent = std::max(shown, (int)(from + 0.01 * (to - from) * percent));
        std::printf("@progress %d %s\n", percent, words);
        std::fflush(stdout);
    }
    int failed(const std::string &what) const // the exit code of an error, its text for the app
    {
        std::string s = what;
        for (char &c : s) if (c == '\n' || c == '\r') c = ' ';
        if (s.find("did not converge") != std::string::npos) { // a person reads this: the numbers of the iteration stay in the log
            const size_t k = s.find("step "), n = k == std::string::npos ? 0 : (size_t)std::atoi(s.c_str() + k + 5);
            s = "the solution did not converge" + (n ? " in step " + std::to_string(n) : "");
        }
        std::printf("@reason %s\n", s.c_str());
        std::fflush(stdout);
        return model ? 1 : 3;
    }
};

// Without close() (a failed run) the unfinished file is removed.
class ResultFile {
    std::string path;
    std::ofstream f;
    std::vector<int64_t> nid;     // node ids in solver order
    std::vector<int> mesh, extra; // nodes of an element; the others (reference nodes)
    NoInitVec<double> row;
    NoInitVec<float> row4;

    void put(const void *p, size_t n) { f.write((const char *)p, (std::streamsize)n); }
    void head(const char *name, int step, int index, int nc, int where, double value, uint64_t count, bool f32 = false)
    {
        const uint32_t h[6] = {(uint32_t)std::strlen(name), (uint32_t)step, (uint32_t)index, (uint32_t)nc, (uint32_t)where, f32 ? 4u : 8u};
        put(h, sizeof h);
        put(&value, 8);
        put(&count, 8);
        put(name, h[0]);
    }
    void rows(const Vec &v, int nc, const std::vector<int> &nodes, double scale, bool f32)
    {
        const std::ptrdiff_t n = (std::ptrdiff_t)nodes.size();
        auto gather = [&](auto &o) { // in parts: the file needs no second copy of a field
            constexpr std::ptrdiff_t part = 16384;
            for (std::ptrdiff_t a = 0; a < n; a += part) {
                const std::ptrdiff_t e = std::min(a + part, n);
                o.resize((size_t)(e - a) * (size_t)nc);
#pragma omp parallel for schedule(static) if (n > FS_PAR_MIN)
                for (std::ptrdiff_t i = a; i < e; i++)
                    for (int c = 0; c < nc; c++) o[(size_t)(i - a) * (size_t)nc + (size_t)c] = (std::decay_t<decltype(o[0])>)(scale * v[(size_t)nc * (size_t)nodes[(size_t)i] + (size_t)c]);
                put(o.data(), o.size() * sizeof o[0]);
            }
        };
        f32 ? gather(row4) : gather(row);
    }
    void ids(const std::vector<int> &nodes)
    {
        std::vector<int64_t> n(nodes.size());
        for (size_t i = 0; i < nodes.size(); i++) n[i] = nid[(size_t)nodes[i]];
        put(n.data(), n.size() * 8);
    }

public:
    ResultFile(const std::string &path_, const Model &m) : path(path_), f(path_ + ".tmp", std::ios::binary), nid(m.nid.begin(), m.nid.end())
    {
        if (!f) fail("cannot write " + path + ".tmp");
        std::vector<char> in((size_t)m.n_nodes, 0);
        for (int v : m.tets) in[(size_t)v] = 1;
        for (int k = 0; k < m.n_nodes; k++) (in[(size_t)k] ? mesh : extra).push_back(k);
        const uint32_t ver[2] = {1, 0};
        const uint64_t n = mesh.size();
        put("SOLVRES1", 8);
        put(ver, 8);
        put(&n, 8);
        ids(mesh);
    }
    bool same_nodes(const Model &m) const { return std::equal(nid.begin(), nid.end(), m.nid.begin(), m.nid.end()); }
    ~ResultFile()
    {
        if (!f.is_open()) return;
        f.close();
        std::error_code ec;
        std::filesystem::remove(path + ".tmp", ec);
    }
    // nc values per node in solver order; refs: also a record for the nodes that belong to no element; f32: as float32
    void nodal(const char *name, int step, int index, int nc, const Vec &v, double value = 0, double scale = 1, bool refs = false, bool f32 = false)
    {
        head(name, step, index, nc, 0, value, mesh.size(), f32);
        rows(v, nc, mesh, scale, f32);
        if (!refs || extra.empty()) return;
        head(name, step, index, nc, 1, value, extra.size(), f32);
        ids(extra);
        rows(v, nc, extra, scale, f32);
    }
    void at(const char *name, int step, int index, int nc, const std::vector<int> &nodes, const std::vector<double> &v, double value = 0) // one row for each of these nodes
    {
        head(name, step, index, nc, 1, value, nodes.size());
        ids(nodes);
        put(v.data(), v.size() * 8);
    }
    void table(const char *name, int nc, const std::vector<double> &v, int step = 0) // plain rows
    {
        head(name, step, 0, nc, 2, 0, v.size() / (size_t)nc);
        put(v.data(), v.size() * 8);
    }
    void close()
    {
        head("end", 0, 0, 0, 2, 0, 0);
        f.close();
        if (!f) fail("cannot write " + path + ".tmp");
        std::filesystem::rename(path + ".tmp", path); // replaces an older file
    }
};

} // namespace fs
