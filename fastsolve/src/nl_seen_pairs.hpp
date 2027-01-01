// The set of (contact pair, slave face or node, master face) that came near each other. Four bytes an entry: the master
// faces of each slave entity in one sorted row, and a small hash table for those that came since the rows were made.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fs {

class SeenPairs {
public:
    bool empty() const { return mf_.empty() && n_new_ == 0; }

    // True when it was not there yet.
    bool insert(int pair, int entity, int mf)
    {
        const uint64_t who = owner(pair, entity);
        const size_t r = (size_t)(std::lower_bound(own_.begin(), own_.end(), who) - own_.begin());
        if (r < own_.size() && own_[r] == who && std::binary_search(mf_.begin() + at_[r], mf_.begin() + at_[r + 1], mf)) return false;
        if (2 * (n_new_ + 1) > new_.size()) {
            if (n_new_ >= std::max<size_t>(4096, mf_.size() / 2)) { pack(); return insert(pair, entity, mf); }
            std::vector<uint64_t> was(std::max<size_t>(256, 2 * new_.size()), NONE);
            was.swap(new_);
            for (uint64_t k : was) if (k != NONE) new_[slot(k)] = k;
        }
        const uint64_t key = (who << 28) | (uint64_t)(uint32_t)mf;
        uint64_t &s = new_[slot(key)];
        if (s == key) return false;
        s = key;
        n_new_++;
        return true;
    }
    // All master faces of one slave entity at once, sorted here; returns how many were not there yet. Quick when the
    // entities come in rising order.
    size_t insert_row(int pair, int entity, std::vector<int> &mf)
    {
        std::sort(mf.begin(), mf.end());
        mf.erase(std::unique(mf.begin(), mf.end()), mf.end());
        if (mf.empty()) return 0;
        if (n_new_ > 0) pack();
        const uint64_t who = owner(pair, entity);
        if (own_.empty() || own_.back() < who) {
            open(who);
            mf_.insert(mf_.end(), mf.begin(), mf.end());
            at_.back() = (std::ptrdiff_t)mf_.size();
            return mf.size();
        }
        size_t n = 0;
        for (int f : mf) n += insert(pair, entity, f);
        return n;
    }
    // Moves the new ones into the rows and gives back the room that is left over.
    void pack()
    {
        if (n_new_ > 0) {
            std::vector<uint64_t> add;
            add.reserve(n_new_);
            for (uint64_t k : new_) if (k != NONE) add.push_back(k);
            std::sort(add.begin(), add.end());
            new_ = {};
            n_new_ = 0;
            SeenPairs all;
            all.own_.reserve(own_.size() + 64);
            all.at_.reserve(own_.size() + 65);
            all.mf_.reserve(mf_.size() + add.size());
            size_t k = 0;
            for (size_t r = 0; r <= own_.size(); r++) {
                for (; k < add.size() && (r == own_.size() || (add[k] >> 28) < own_[r]); k++) {
                    if (all.own_.empty() || all.own_.back() != add[k] >> 28) all.open(add[k] >> 28);
                    all.mf_.push_back(master(add[k]));
                    all.at_.back()++;
                }
                if (r == own_.size()) break;
                all.open(own_[r]);
                const auto end = mf_.begin() + at_[r + 1];
                for (auto it = mf_.begin() + at_[r]; it != end || (k < add.size() && add[k] >> 28 == own_[r]);) {
                    const bool from_new = k < add.size() && add[k] >> 28 == own_[r] && (it == end || master(add[k]) < *it);
                    all.mf_.push_back(from_new ? master(add[k++]) : *it++);
                }
                all.at_.back() = (std::ptrdiff_t)all.mf_.size();
            }
            own_.swap(all.own_); at_.swap(all.at_); mf_.swap(all.mf_);
        }
        own_.shrink_to_fit(); at_.shrink_to_fit(); mf_.shrink_to_fit();
    }
    // f(pair, entity, first master face, end); an entity may come more than once
    template <class F> void rows(F &&f) const
    {
        for (size_t r = 0; r < own_.size(); r++) f((int)(own_[r] >> 28), (int)(own_[r] & LOW), mf_.data() + at_[r], mf_.data() + at_[r + 1]);
        for (uint64_t k : new_)
            if (k != NONE) { const int m = master(k); f((int)(k >> 56), (int)((k >> 28) & LOW), &m, &m + 1); }
    }

private:
    static constexpr uint64_t NONE = ~0ULL, LOW = 0x0FFFFFFFULL;
    // Up to 255 contact pairs, 2^28 slave entities and 2^28 master faces
    static uint64_t owner(int pair, int entity) { return ((uint64_t)(uint8_t)pair << 28) | (uint64_t)(uint32_t)entity; }
    static int master(uint64_t key) { return (int)(key & LOW); }
    size_t slot(uint64_t key) const // of the key, or the free one where it belongs
    {
        const size_t mask = new_.size() - 1;
        size_t i = (size_t)((key * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
        while (new_[i] != NONE && new_[i] != key) i = (i + 1) & mask;
        return i;
    }
    void open(uint64_t who)
    {
        if (at_.empty()) at_.push_back(0);
        own_.push_back(who);
        at_.push_back(at_.back());
    }

    std::vector<uint64_t> own_;       // rising: contact pair and slave entity of each row
    std::vector<std::ptrdiff_t> at_;  // own_.size() + 1: where the rows begin
    std::vector<int> mf_;
    std::vector<uint64_t> new_;       // open addressing, at most half full, a power of two
    size_t n_new_ = 0;
};

} // namespace fs
