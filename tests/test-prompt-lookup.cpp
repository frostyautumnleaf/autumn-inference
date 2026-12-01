// the prompt lookup drafter (common/prompt-lookup.h, from Lamina): its proposals, and that undoing a history's end
// (assign / truncate) leaves the index as indexing the shorter history alone would

#include "prompt-lookup.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static std::vector<int32_t> make_text(int n, uint32_t seed) {
    std::vector<int32_t> t;
    uint32_t x = seed;
    for (int i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        t.push_back((int32_t) (x >> 20) % 50); // a small vocabulary: trigrams recur
    }
    return t;
}

int main() {
    // a text that repeats: after the first copy's start, the next tokens are the first copy's
    {
        std::vector<int32_t> unit = make_text(64, 7);
        std::vector<int32_t> hist = unit;
        hist.insert(hist.end(), unit.begin(), unit.begin() + 24); // the second copy, 24 tokens in

        common_prompt_lookup lookup(16, 32, 1024);
        lookup.assign(hist.data(), hist.size());

        int32_t out[7];
        const int k = lookup.propose(7, out);
        CHECK(k == 7);
        CHECK(lookup.last_match() >= 16);
        for (int i = 0; i < k; ++i) {
            CHECK(out[i] == unit[24 + i]);
        }
    }

    // no earlier occurrence: no proposal
    {
        std::vector<int32_t> hist;
        for (int i = 0; i < 100; ++i) {
            hist.push_back(1000 + i);
        }
        common_prompt_lookup lookup(16, 32, 1024);
        lookup.assign(hist.data(), hist.size());
        int32_t out[7];
        CHECK(lookup.propose(7, out) == 0);
        CHECK(lookup.last_match() == 0);
    }

    // a match shorter than min_match proposes nothing
    {
        std::vector<int32_t> hist = {5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8};
        common_prompt_lookup lookup(16, 32, 1024);
        lookup.assign(hist.data(), hist.size());
        int32_t out[4];
        CHECK(lookup.propose(4, out) == 0);

        common_prompt_lookup lookup4(4, 32, 1024);
        lookup4.assign(hist.data(), hist.size());
        CHECK(lookup4.propose(4, out) == 4);
        CHECK(out[0] == 9 && lookup4.last_match() >= 4);
    }

    // assign over a history that shares a prefix gives the proposals of a fresh index
    for (uint32_t seed = 1; seed <= 20; ++seed) {
        std::vector<int32_t> a = make_text(3000, seed);
        std::vector<int32_t> b(a.begin(), a.begin() + 2000);
        const std::vector<int32_t> tail = make_text(1500, seed + 100);
        b.insert(b.end(), tail.begin(), tail.end());
        // quote part of the shared prefix, so that the lookups have something to find
        b.insert(b.end(), a.begin() + 100, a.begin() + 140);

        common_prompt_lookup reused(8, 32, 64); // small: the table is rebuilt on the way
        reused.assign(a.data(), a.size());
        reused.assign(b.data(), b.size());

        common_prompt_lookup fresh(8, 32, 64);
        fresh.assign(b.data(), b.size());

        for (int step = 0; step < 40; ++step) {
            int32_t o1[7], o2[7];
            const int k1 = reused.propose(7, o1);
            const int k2 = fresh.propose(7, o2);
            CHECK(k1 == k2);
            CHECK(reused.last_match() == fresh.last_match());
            for (int i = 0; i < k1; ++i) {
                CHECK(o1[i] == o2[i]);
            }
            // extend both by the next token of the text
            const int32_t next = a[(size_t) (140 + step)];
            reused.append(next);
            fresh.append(next);
        }
    }

    // truncate then append equals the same history indexed once
    {
        std::vector<int32_t> a = make_text(500, 3);
        common_prompt_lookup x(6, 32, 32);
        x.append(a.data(), a.size());
        x.truncate(300);
        x.append(a.data() + 300, 200);

        common_prompt_lookup y(6, 32, 32);
        y.append(a.data(), a.size());

        int32_t o1[7], o2[7];
        CHECK(x.propose(7, o1) == y.propose(7, o2));
        CHECK(x.last_match() == y.last_match());
    }

    printf("OK\n");
    return 0;
}
