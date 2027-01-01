// FSMESH01 binary mesh reader for *MESH BINARY (format in mesh_bin.hpp).
#include "mesh_bin.hpp"
#include "fastsolve.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace fs {

namespace {

struct File {
    std::FILE *f = nullptr;
    ~File() { if (f) std::fclose(f); }
};

inline uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
inline uint64_t le64(const unsigned char *p) { return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32); }

} // namespace

void read_mesh_bin(const std::string &path, Deck &D, const std::string &where)
{
    static_assert(sizeof(double) == 8 && sizeof(int64_t) == 8, "FSMESH01 needs 8-byte double and int64");
    const std::string pre = where + ": *MESH BINARY (" + path + "): ";
    File h;
    h.f = std::fopen(path.c_str(), "rb");
    if (!h.f) fail(pre + "cannot open the file");
    std::FILE *f = h.f;
    const int64_t size = (int64_t)std::ifstream(path, std::ios::binary | std::ios::ate).tellg();
    if (size < 0) fail(pre + "cannot seek");
    if (size < 40) fail(pre + "file of " + std::to_string(size) + " bytes is shorter than the 40-byte header");
    uint64_t rem = (uint64_t)size - 40;

    auto read = [&](void *dst, uint64_t bytes, const char *what) {
        if (bytes > rem) fail(pre + "truncated in " + what + " (needs " + std::to_string(bytes) + " more bytes, " + std::to_string(rem) + " left)");
        if (bytes && std::fread(dst, 1, (size_t)bytes, f) != (size_t)bytes) fail(pre + "read error in " + what);
        rem -= bytes;
    };

    unsigned char hd[40];
    if (std::fread(hd, 1, 40, f) != 40) fail(pre + "read error in the header");
    if (std::memcmp(hd, "FSMESH01", 8) != 0) fail(pre + "not a FSMESH01 file (bad magic)");
    const uint32_t version = le32(hd + 8), flags = le32(hd + 12);
    if (version != 1) fail(pre + "version " + std::to_string(version) + " is not handled (supported: 1)");
    if (flags & ~7u) fail(pre + "flags " + std::to_string(flags) + " are not handled (known bits: 1, 2, 4)");
    const bool implicit_ids = flags & 1u, i32_conn = flags & 2u, i32_sets = flags & 4u;
    // n int32 values read into the front of dst (room for n int64), then widened in place from the back
    auto read_ids = [&](int64_t *dst, uint64_t n, bool i32, const char *what) {
        if (!i32) { read(dst, 8 * n, what); return; }
        read(dst, 4 * n, what);
        const unsigned char *src = reinterpret_cast<const unsigned char *>(dst);
        for (uint64_t i = n; i-- > 0;) {
            int32_t v;
            std::memcpy(&v, src + 4 * i, 4);
            const int64_t w = v;
            std::memcpy(dst + i, &w, 8);
        }
    };
    const uint64_t n_nodes = le64(hd + 16), n_elems = le64(hd + 24);
    const uint32_t n_nsets = le32(hd + 32), n_elsets = le32(hd + 36);

    // nodes: 8 (id) + 24 (xyz) bytes each
    if (n_nodes > rem / (implicit_ids ? 24 : 32)) fail(pre + "truncated: " + std::to_string(n_nodes) + " nodes need more bytes than the file holds");
    const size_t base_n = D.nid.size();
    D.nid.resize(base_n + (size_t)n_nodes);
    D.X.resize(3 * (base_n + (size_t)n_nodes));
    if (implicit_ids)
        for (uint64_t i = 0; i < n_nodes; i++) D.nid[base_n + (size_t)i] = (int64_t)i + 1;
    else
        read(D.nid.data() + base_n, 8 * n_nodes, "the node ids");
    read(D.X.data() + 3 * base_n, 24 * n_nodes, "the node coordinates");
    for (size_t i = base_n; i < D.nid.size(); i++)
        if (D.nid[i] <= 0) fail(pre + "node id " + std::to_string(D.nid[i]) + " at position " + std::to_string(i - base_n + 1) + " must be positive");
    for (size_t i = 3 * base_n; i < D.X.size(); i++)
        if (!std::isfinite(D.X[i])) fail(pre + "node " + std::to_string(D.nid[i / 3]) + " has a non-finite coordinate");

    // elements: 8 (id, none if implicit) + 80 (10 int64 node ids) or 40 (10 int32) bytes each
    if (n_elems > rem / ((implicit_ids ? 0 : 8) + (i32_conn ? 40 : 80))) fail(pre + "truncated: " + std::to_string(n_elems) + " elements need more bytes than the file holds");
    const size_t base_e = D.eid.size(), base_c = D.conn.size();
    D.eid.resize(base_e + (size_t)n_elems);
    D.conn.resize(base_c + 10 * (size_t)n_elems);
    if (implicit_ids)
        for (uint64_t i = 0; i < n_elems; i++) D.eid[base_e + (size_t)i] = (int64_t)i + 1;
    else
        read(D.eid.data() + base_e, 8 * n_elems, "the element ids");
    read_ids(D.conn.data() + base_c, 10 * n_elems, i32_conn, "the element connectivity");
    for (size_t i = base_e; i < D.eid.size(); i++)
        if (D.eid[i] <= 0) fail(pre + "element id " + std::to_string(D.eid[i]) + " at position " + std::to_string(i - base_e + 1) + " must be positive");
    for (size_t i = base_c; i < D.conn.size(); i++)
        if (D.conn[i] <= 0)
            fail(pre + "element " + std::to_string(D.eid[base_e + (i - base_c) / 10]) + " refers to node id " + std::to_string(D.conn[i]) + ", which must be positive");

    auto read_sets = [&](uint32_t n, std::map<std::string, std::vector<int64_t>> &sets, const char *kind) {
        for (uint32_t r = 0; r < n; r++) {
            const std::string rec = std::string(kind) + " record " + std::to_string(r + 1);
            unsigned char rh[12];
            read(rh, 12, (rec + " header").c_str());
            const uint32_t name_len = le32(rh);
            const uint64_t count = le64(rh + 4);
            if (name_len == 0) fail(pre + rec + " has an empty name");
            if (name_len > rem) fail(pre + "truncated in " + rec + " name (" + std::to_string(name_len) + " bytes, " + std::to_string(rem) + " left)");
            std::string name(name_len, '\0');
            read(&name[0], name_len, (rec + " name").c_str());
            for (char &c : name)
                if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
            if (count > rem / (i32_sets ? 4 : 8)) fail(pre + "truncated in " + rec + " ('" + name + "', " + std::to_string(count) + " ids)");
            std::vector<int64_t> &dst = sets[name];
            const size_t base = dst.size();
            dst.resize(base + (size_t)count);
            read_ids(dst.data() + base, count, i32_sets, (rec + " ids").c_str());
            for (size_t i = base; i < dst.size(); i++)
                if (dst[i] <= 0) fail(pre + rec + " ('" + name + "') holds id " + std::to_string(dst[i]) + ", which must be positive");
        }
    };
    read_sets(n_nsets, D.nsets, "node set");
    read_sets(n_elsets, D.elsets, "element set");
    if (rem != 0) fail(pre + std::to_string(rem) + " trailing bytes after the last set record");
}

} // namespace fs
