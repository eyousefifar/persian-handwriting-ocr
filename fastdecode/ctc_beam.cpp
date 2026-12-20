// CTC prefix beam search with a word-level n-gram LM in ARPA form.
//
// A drop-in for pyctcdecode's decode() + KenLM for a character alphabet: the same search, the same scoring
// (alpha/beta shallow fusion, unknown-word offsets, partial-word prefix penalty, beam pruning, history pruning and
// the end-of-sentence bonus), but in C++ and on a thread pool inside the process, instead of Python objects in a
// pool of forked workers.  The LM is read straight from the ARPA file; no KenLM is needed at run time.
//
//   fd_lm_load(arpa)                          -> handle
//   fd_lm_score(lm, "w1 w2 ..", bos, eos)     -> log10 probability (to compare against kenlm.Model.score)
//   fd_decode_batch(...)                      -> texts for every line, see fastdecode/native.py
//
// Only what this project's decoder uses is implemented: n-gram order <= 3, character labels (no BPE), no hotwords,
// the LM boundary scoring on, history pruning on.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 NONE = 0xFFFFFFFFu;
constexpr u64 EMPTY = ~0ULL;
constexpr double LN10 = 2.302585092994045684;
constexpr u64 P = 0x100000001B3ULL;  // FNV prime: hashes are polynomials over bytes, so a prefix hash extends
constexpr int MAX_LABEL_CP = 4;

inline u64 mix(u64 x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline u64 hbyte(u64 h, unsigned char b) { return (h ^ b) * P; }

inline u64 hbytes(u64 h, const char* s, size_t n) {
    for (size_t i = 0; i < n; i++) h = hbyte(h, (unsigned char)s[i]);
    return h;
}

inline u64 upow(size_t n) {
    u64 r = 1;
    while (n--) r *= P;
    return r;
}

int utf8_step(const char* s, size_t n, u32* cp) {
    unsigned char c = (unsigned char)s[0];
    int len;
    if (c < 0x80) { *cp = c; len = 1; }
    else if ((c & 0xE0) == 0xC0) { *cp = c & 0x1F; len = 2; }
    else if ((c & 0xF0) == 0xE0) { *cp = c & 0x0F; len = 3; }
    else { *cp = c & 0x07; len = 4; }
    for (int k = 1; k < len && (size_t)k < n; k++) *cp = (*cp << 6) | ((unsigned char)s[k] & 0x3F);
    return len;
}

int utf8_cps(const char* s, size_t n, u32* out, int cap) {
    int m = 0;
    for (size_t i = 0; i < n && m < cap;) i += (size_t)utf8_step(s + i, n - i, &out[m++]);
    return m;
}

// ---- language model -------------------------------------------------------------------------------

struct Table {
    std::vector<u64> keys;
    std::vector<float> logp, bo;
    size_t mask = 0;

    void init(size_t n) {
        size_t s = 16;
        while (s < n * 2) s <<= 1;
        keys.assign(s, EMPTY);
        logp.assign(s, 0.f);
        bo.assign(s, 0.f);
        mask = s - 1;
    }
    void insert(u64 key, float p, float b) {
        size_t i = mix(key) & mask;
        while (keys[i] != EMPTY) {
            if (keys[i] == key) return;
            i = (i + 1) & mask;
        }
        keys[i] = key;
        logp[i] = p;
        bo[i] = b;
    }
    inline bool find(u64 key, float& p, float* b = nullptr) const {
        size_t i = mix(key) & mask;
        for (;;) {
            u64 k = keys[i];
            if (k == key) {
                p = logp[i];
                if (b) *b = bo[i];
                return true;
            }
            if (k == EMPTY) return false;
            i = (i + 1) & mask;
        }
    }
};

struct Trie {
    std::vector<u32> kid, cp;  // one slot per edge
    std::vector<u32> first, count, word;  // one per node: kid/first..first+count are its children, sorted by code point

    u32 add() {
        first.push_back(0);
        count.push_back(0);
        word.push_back(NONE);
        return (u32)word.size() - 1;
    }
    inline u32 child(u32 node, u32 c) const {
        u32 n = count[node], s = first[node];
        if (n <= 8) {
            for (u32 i = 0; i < n; i++)
                if (cp[s + i] == c) return kid[s + i];
            return NONE;
        }
        u32 lo = 0, hi = n;
        while (lo < hi) {
            u32 mid = (lo + hi) >> 1;
            if (cp[s + mid] < c) lo = mid + 1;
            else hi = mid;
        }
        return (lo < n && cp[s + lo] == c) ? kid[s + lo] : NONE;
    }
};

struct LM {
    Table bi, tri;
    std::vector<float> uni_logp, uni_bo;
    std::vector<std::string> words;
    std::unordered_map<std::string, u32> ids;
    Trie trie;
    u32 bos = NONE, eos = NONE, unk = NONE;
    int order = 1;

    static inline u64 key2(u32 a, u32 b) { return ((u64)a << 21) | b; }
    static inline u64 key3(u32 a, u32 b, u32 c) { return ((u64)a << 42) | ((u64)b << 21) | c; }

    // A state is the last two words: (a, b) with b the most recent; b == NONE: no context; a == NONE: one word.
    // Standard backoff: the longest n-gram that exists, plus the backoff weights of the shorter contexts skipped.
    inline float score10(u32 a, u32 b, u32 w, u32& na, u32& nb) const {
        na = b;
        nb = w;
        float acc = 0.f, p, bo;
        if (a != NONE) {
            if (tri.find(key3(a, b, w), p)) return p;
            if (bi.find(key2(a, b), p, &bo)) acc += bo;
        }
        if (b != NONE) {
            if (bi.find(key2(b, w), p, &bo)) return acc + p;
            acc += uni_bo[b];
        }
        return acc + uni_logp[w];
    }

    u32 index(const char* s, size_t n) const {
        auto it = ids.find(std::string(s, n));
        return it == ids.end() ? unk : it->second;
    }

    // log10 probability of a space-separated word sequence, optionally with <s> ... </s> around it.
    double score(const char* text, bool with_bos, bool with_eos) const {
        u32 a = NONE, b = with_bos ? bos : NONE;
        double total = 0;
        const char* p = text;
        const char* end = text + strlen(text);
        while (p < end) {
            while (p < end && *p == ' ') p++;
            const char* q = p;
            while (q < end && *q != ' ') q++;
            if (q > p) total += score10(a, b, index(p, (size_t)(q - p)), a, b);
            p = q;
        }
        if (with_eos) total += score10(a, b, eos, a, b);
        return total;
    }
};

std::vector<std::string_view> split(const char* s, size_t n) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) i++;
        size_t j = i;
        while (j < n && s[j] != ' ' && s[j] != '\t' && s[j] != '\r') j++;
        if (j > i) out.emplace_back(s + i, j - i);
        i = j;
    }
    return out;
}

bool read_file(const char* path, std::string& buf) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf.resize((size_t)n);
    bool ok = n >= 0 && fread(buf.data(), 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok;
}

LM* load_lm(const char* path) {
    std::string buf;
    if (!read_file(path, buf)) {
        fprintf(stderr, "fastdecode: cannot read %s\n", path);
        return nullptr;
    }
    LM* lm = new LM();
    size_t counts[4] = {0, 0, 0, 0};
    int section = 0;
    const char* p = buf.data();
    const char* end = p + buf.size();
    std::vector<std::string_view> tok;
    // pass 1: the vocabulary, and how many n-grams each section has
    while (p < end) {
        const char* eol = (const char*)memchr(p, '\n', (size_t)(end - p));
        if (!eol) eol = end;
        size_t n = (size_t)(eol - p);
        if (n && *p == '\\') {
            section = (n > 3 && p[1] >= '1' && p[1] <= '3' && p[2] == '-') ? p[1] - '0' : 0;
            if (n > 4 && p[1] >= '4' && p[2] == '-') {
                fprintf(stderr, "fastdecode: %s has n-grams above order 3, which fastdecode does not support\n", path);
                delete lm;
                return nullptr;
            }
        } else if (section) {
            tok = split(p, n);
            if (tok.size() >= 2) {
                counts[section]++;
                if (section == 1) {
                    lm->ids.emplace(std::string(tok[1]), (u32)lm->words.size());
                    lm->words.emplace_back(tok[1]);
                }
            }
        }
        p = eol + 1;
    }
    size_t v = lm->words.size();
    lm->uni_logp.assign(v, 0.f);
    lm->uni_bo.assign(v, 0.f);
    lm->bi.init(counts[2]);
    lm->tri.init(counts[3]);
    // pass 2: the probabilities
    section = 0;
    p = buf.data();
    while (p < end) {
        const char* eol = (const char*)memchr(p, '\n', (size_t)(end - p));
        if (!eol) eol = end;
        size_t n = (size_t)(eol - p);
        if (n && *p == '\\') {
            section = (n > 3 && p[1] >= '1' && p[1] <= '3' && p[2] == '-') ? p[1] - '0' : 0;
        } else if (section) {
            tok = split(p, n);
            if (tok.size() < (size_t)section + 1) {
                p = eol + 1;
                continue;
            }
            float logp = (float)strtod(std::string(tok[0]).c_str(), nullptr);
            float backoff = tok.size() > (size_t)section + 1 ? (float)strtod(std::string(tok.back()).c_str(), nullptr) : 0.f;
            if (section == 1) {
                u32 id = lm->ids.at(std::string(tok[1]));
                lm->uni_logp[id] = logp;
                lm->uni_bo[id] = backoff;
            } else if (section == 2) {
                lm->bi.insert(LM::key2(lm->index(tok[1].data(), tok[1].size()), lm->index(tok[2].data(), tok[2].size())), logp, backoff);
            } else {
                lm->tri.insert(LM::key3(lm->index(tok[1].data(), tok[1].size()), lm->index(tok[2].data(), tok[2].size()),
                                        lm->index(tok[3].data(), tok[3].size())),
                               logp, 0.f);
            }
        }
        p = eol + 1;
    }
    lm->order = counts[3] ? 3 : counts[2] ? 2 : 1;
    lm->bos = lm->index("<s>", 3);
    lm->eos = lm->index("</s>", 4);
    lm->unk = lm->ids.count("<unk>") ? lm->ids.at("<unk>") : NONE;
    if (lm->unk == NONE) {
        fprintf(stderr, "fastdecode: %s has no <unk> word\n", path);
        delete lm;
        return nullptr;
    }
    // prefix trie over the vocabulary, by code point, so a partial word can be checked against it as it grows
    std::vector<std::vector<u32>> cps(v);
    std::vector<u32> order((size_t)v);
    for (size_t i = 0; i < v; i++) {
        order[i] = (u32)i;
        for (size_t j = 0; j < lm->words[i].size();) {
            u32 cp[1];
            j += (size_t)utf8_step(lm->words[i].data() + j, lm->words[i].size() - j, cp);
            cps[i].push_back(cp[0]);
        }
    }
    std::sort(order.begin(), order.end(), [&](u32 x, u32 y) { return cps[x] < cps[y]; });
    lm->trie.add();
    struct Frame { u32 node; size_t lo, hi, d; };
    std::vector<Frame> stack{{0, 0, (size_t)v, 0}};
    while (!stack.empty()) {
        Frame f = stack.back();
        stack.pop_back();
        size_t lo = f.lo, hi = f.hi, d = f.d;
        if (lo < hi && cps[order[lo]].size() == d) {
            lm->trie.word[f.node] = order[lo];
            while (lo < hi && cps[order[lo]].size() == d) lo++;  // a word listed twice
        }
        size_t first = lm->trie.cp.size();
        while (lo < hi) {
            u32 c = cps[order[lo]][d];
            size_t j = lo;
            while (j < hi && cps[order[j]][d] == c) j++;
            u32 child = lm->trie.add();
            lm->trie.cp.push_back(c);
            lm->trie.kid.push_back(child);
            stack.push_back({child, lo, j, d + 1});
            lo = j;
        }
        lm->trie.first[f.node] = (u32)first;
        lm->trie.count[f.node] = (u32)(lm->trie.cp.size() - first);
    }
    return lm;
}

// ---- search ---------------------------------------------------------------------------------------

struct Hyp {
    double logit, raw;  // CTC log-probability; LM score of the finished words (nats, alpha and beta applied)
    float partial;          // unknown-prefix penalty of the unfinished word
    double score;           // logit + raw + partial
    u32 node;  // text: the words finished so far, as a node in the line's tree of texts
    u32 poff;  // the unfinished word: bytes in the arena
    u32 trie;  // its node in the vocabulary trie, NONE once it is no prefix of any word
    u32 w1, w2;  // LM state: the last one or two finished words
    u64 thash, phash, k1, k2;  // hashes: of the text, the unfinished word, and the text's last two words
    u16 plen, pn;  // unfinished word: bytes, characters
    int16_t last;  // last class: 0 blank, -1 none
};

struct Node {
    u32 parent, off, id;  // the word that ends this text: where its bytes are, its id (or <unk>)
    u64 whash, prev, thash;
    u16 len;
};

struct StampTable {  // open addressing with generation stamps: clearing is one increment
    std::vector<u64> keys;
    std::vector<u32> value, stamp;
    u32 gen = 0;
    size_t mask = 0;

    void reset(size_t n) {
        size_t s = 16;
        while (s < n * 2) s <<= 1;
        if (s != keys.size()) {
            keys.assign(s, 0);
            value.assign(s, 0);
            stamp.assign(s, 0);
            mask = s - 1;
        }
        if (++gen == 0) {
            std::fill(stamp.begin(), stamp.end(), 0);
            gen = 1;
        }
    }
    // the index stored under `key`, or NONE
    inline u32 get(u64 key) const {
        size_t i = mix(key) & mask;
        for (;;) {
            if (stamp[i] != gen) return NONE;
            if (keys[i] == key) return value[i];
            i = (i + 1) & mask;
        }
    }
    inline void put(u64 key, u32 val) {
        size_t i = mix(key) & mask;
        while (stamp[i] == gen) {
            if (keys[i] == key) return;
            i = (i + 1) & mask;
        }
        stamp[i] = gen;
        keys[i] = key;
        value[i] = val;
    }
};

struct Ctx {
    std::vector<Hyp> beams, raw, cand;
    std::vector<Node> nodes;
    std::vector<char> arena;
    std::vector<u32> keep;
    StampTable merge, history;
    struct { int idx; float logp; } tokens[4096];
};

inline double lse(double a, double b) {
    return a >= b ? a + std::log1p(std::exp(b - a)) : b + std::log1p(std::exp(a - b));
}

struct Label {
    char bytes[5];  // UTF-8
    u32 cps[MAX_LABEL_CP];
    int nbytes, ncp;
};

struct Decoder {
    const LM& lm;
    std::vector<Label> labels;
    int space = -1;

    Decoder(const LM& m, const char* const* label_bytes, const int* label_lens, int n) : lm(m) {
        labels.resize((size_t)n + 1);
        for (int i = 0; i < n; i++) {
            Label& l = labels[i + 1];
            l.nbytes = std::min(label_lens[i], 4);
            memcpy(l.bytes, label_bytes[i], (size_t)l.nbytes);
            l.bytes[l.nbytes] = 0;
            l.ncp = utf8_cps(l.bytes, (size_t)l.nbytes, l.cps, MAX_LABEL_CP);
            if (l.nbytes == 1 && l.bytes[0] == ' ') space = i + 1;
        }
    }

    void decode_line(const float* data, int t_max, int C, int T, int beam_width, double beam_prune, double token_min,
                     double alpha, double beta, double unk_off, Ctx& cx, char* out, int out_cap) const {
        cx.nodes.clear();
        cx.arena.clear();
        cx.beams.clear();
        Node root{NONE, 0, NONE, 0, 0, 0, 0};
        cx.nodes.push_back(root);
        Hyp start{};
        start.node = 0;
        start.trie = 0;
        start.w1 = NONE;
        start.w2 = lm.bos;
        start.last = -1;
        cx.beams.push_back(start);
        const double scale = alpha * LN10;
        for (int t = 0; t < T; t++) {
            const float* row = data + (size_t)t * C;
            int best = 0;
            float bv = row[0];
            int nt = 0;
            for (int c = 0; c < C; c++) {
                float v = row[c];
                if (v >= token_min) {
                    cx.tokens[nt].idx = c;
                    cx.tokens[nt].logp = v;
                    nt++;
                }
                if (v > bv) { bv = v; best = c; }
            }
            if (bv < token_min) {  // the best class always gets a chance
                cx.tokens[nt].idx = best;
                cx.tokens[nt].logp = bv;
                nt++;
            }
            // 1. extend every beam with every candidate class
            cx.raw.clear();
            size_t nb = cx.beams.size();
            cx.raw.reserve(nb * (size_t)nt);
            for (size_t ib = 0; ib < nb; ib++) {
                const Hyp b = cx.beams[ib];
                for (int k = 0; k < nt; k++) {
                    int c = cx.tokens[k].idx;
                    float lp = cx.tokens[k].logp;
                    Hyp h = b;
                    if (c == 0 || c == b.last) {  // blank, or the same character again: nothing changes
                        h.logit += lp;
                        h.last = c;
                        cx.raw.push_back(h);
                    } else if (c == space) {  // the unfinished word ends: score it
                        if (b.plen) {
                            u32 id = (b.trie != NONE && lm.trie.word[b.trie] != NONE) ? lm.trie.word[b.trie] : lm.unk;
                            double s = lm.score10(b.w1, b.w2, id, h.w1, h.w2);
                            if (id == lm.unk) s += unk_off;
                            h.raw += scale * s + beta;
                            Node n{};
                            n.parent = b.node;
                            n.off = b.poff;
                            n.len = b.plen;
                            n.id = id;
                            n.whash = b.phash;
                            const Node& parent = cx.nodes[b.node];
                            n.prev = parent.whash;
                            n.thash = (parent.thash * P + ' ') * upow(b.plen) + b.phash;
                            cx.nodes.push_back(n);
                            h.node = (u32)cx.nodes.size() - 1;
                            h.k1 = n.prev;
                            h.k2 = n.whash;
                            h.thash = n.thash;
                            h.poff = 0;
                            h.plen = 0;
                            h.pn = 0;
                            h.trie = 0;
                            h.phash = 0;
                            h.partial = 0.f;
                        }
                        h.logit += lp;
                        h.last = c;
                        cx.raw.push_back(h);
                    } else {  // one more character of the unfinished word
                        const Label& l = labels[c];
                        u32 tr = b.trie;
                        for (int q = 0; q < l.ncp && tr != NONE; q++) tr = lm.trie.child(tr, l.cps[q]);
                        size_t off = cx.arena.size();
                        cx.arena.resize(off + b.plen + (size_t)l.nbytes);  // then copy: the source moves with a resize
                        memcpy(cx.arena.data() + off, cx.arena.data() + b.poff, b.plen);
                        memcpy(cx.arena.data() + off + b.plen, l.bytes, (size_t)l.nbytes);
                        if (b.plen > 4096) { fprintf(stderr, "fastdecode: part of %u bytes at frame %d/%d\n", b.plen, t, T); abort(); }
                        h.poff = (u32)off;
                        h.plen = (u16)(b.plen + l.nbytes);
                        h.pn = (u16)(b.pn + l.ncp);
                        h.trie = tr;
                        h.phash = hbytes(b.phash, l.bytes, (size_t)l.nbytes);
                        h.partial = tr == NONE ? (float)(unk_off * (h.pn > 6 ? h.pn / 6.0 : 1.0)) : 0.f;
                        h.logit += lp;
                        h.last = c;
                        cx.raw.push_back(h);
                    }
                }
            }
            // 2. beams that spell the same thing pool their probability
            cx.cand.clear();
            cx.merge.reset(cx.raw.size());
            for (size_t i = 0; i < cx.raw.size(); i++) {
                Hyp& h = cx.raw[i];
                u64 key = mix(h.thash ^ mix(h.phash) * 0x9E3779B97F4A7C15ULL) ^ ((u64)(h.last + 1) * 0xD6E8FEB86659FD93ULL);
                u32 at = cx.merge.get(key);
                if (at == NONE) {
                    cx.merge.put(key, (u32)cx.cand.size());
                    cx.cand.push_back(h);
                } else {
                    cx.cand[at].logit = lse(cx.cand[at].logit, h.logit);
                }
            }
            // 3. score, drop what is far behind the best, keep the best beam_width
            double top = -INFINITY;
            for (Hyp& h : cx.cand) {
                h.score = h.logit + h.raw + h.partial;
                if (h.score > top) top = h.score;
            }
            cx.keep.clear();
            double floor_ = top + beam_prune;
            for (size_t i = 0; i < cx.cand.size(); i++)
                if (cx.cand[i].score >= floor_) cx.keep.push_back((u32)i);
            auto better = [&](u32 x, u32 y) {
                float a = cx.cand[x].score, b = cx.cand[y].score;
                return a != b ? a > b : x < y;
            };
            size_t width = std::min(cx.keep.size(), (size_t)beam_width);
            if (width < cx.keep.size()) {
                std::nth_element(cx.keep.begin(), cx.keep.begin() + (ptrdiff_t)width, cx.keep.end(), better);
                cx.keep.resize(width);
            }
            std::sort(cx.keep.begin(), cx.keep.end(), better);
            // 4. among beams whose future is the same (same last words, same unfinished word, same last class) keep the best
            cx.beams.clear();
            cx.history.reset(width * 2);
            for (u32 i : cx.keep) {
                const Hyp& h = cx.cand[i];
                u64 key = mix(h.k1 ^ mix(h.k2) * 0x9E3779B97F4A7C15ULL) ^ mix(h.phash ^ ((u64)(h.last + 1) << 56));
                if (cx.history.get(key) != NONE) continue;
                cx.history.put(key, 1);
                cx.beams.push_back(h);
            }
        }
        // 5. the end of the sentence: score the last word with </s> after it, as pyctcdecode does (an empty last
        //    word is scored as <unk>, also as pyctcdecode does)
        const Hyp* best_h = nullptr;
        double best = -INFINITY;
        for (const Hyp& b : cx.beams) {
            u32 a, c;
            double s;
            if (b.plen) {
                u32 id = (b.trie != NONE && lm.trie.word[b.trie] != NONE) ? lm.trie.word[b.trie] : lm.unk;
                s = lm.score10(b.w1, b.w2, id, a, c);
                if (id == lm.unk) s += unk_off;
            } else {
                s = lm.score10(b.w1, b.w2, lm.unk, a, c) + unk_off;
            }
            s += lm.score10(a, c, lm.eos, a, c);
            double total = b.logit + b.raw + scale * s + beta;
            if (total > best) {
                best = total;
                best_h = &b;
            }
        }
        // 6. text of the best beam: its words, then its unfinished word
        const Hyp& h = *best_h;
        std::vector<u32> chain;
        for (u32 n = h.node; n != NONE; n = cx.nodes[n].parent) chain.push_back(n);
        int len = 0;
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            const Node& n = cx.nodes[*it];
            if (it != chain.rbegin() && len < out_cap - 1) out[len++] = ' ';
            for (u16 i = 0; i < n.len && len < out_cap - 1; i++) out[len++] = cx.arena[n.off + i];
        }
        if (h.plen) {
            if (!chain.empty() && len < out_cap - 1) out[len++] = ' ';
            for (u16 i = 0; i < h.plen && len < out_cap - 1; i++) out[len++] = cx.arena[h.poff + i];
        }
        out[len] = 0;
    }
};

}  // namespace

// ---- C interface ----------------------------------------------------------------------------------

extern "C" {

void* fd_lm_load(const char* arpa) { return load_lm(arpa); }

void fd_lm_free(void* lm) { delete (LM*)lm; }

int fd_lm_vocab(void* lm) { return (int)((LM*)lm)->words.size(); }

int fd_lm_order(void* lm) { return ((LM*)lm)->order; }

double fd_lm_score(void* lm, const char* text, int bos, int eos) { return ((LM*)lm)->score(text, bos != 0, eos != 0); }

void* fd_decoder_new(void* lm, const char** labels, const int* lens, int n) {
    return new Decoder(*(const LM*)lm, labels, lens, n);
}

void fd_decoder_free(void* d) { delete (Decoder*)d; }

// data: n lines of at most t_max frames x c classes, float32 log-probabilities, row-major; lengths: frames per line.
// Writes every line's text (UTF-8, NUL-terminated) at out + i * out_stride.  Returns 0, or -1 on a bad argument.
int fd_decode_batch(void* d, const float* data, int n, int t_max, int c, const int* lengths, int beam_width,
                    double beam_prune_logp, double token_min_logp, double alpha, double beta, double unk_score_offset,
                    int threads, char* out, int out_stride) {
    Decoder* dec = (Decoder*)d;
    if (n <= 0) return 0;
    if (t_max <= 0 || c <= 0 || beam_width <= 0 || out_stride <= 0 || dec->space < 0) return -1;
    for (int i = 0; i < n; i++)
        if (lengths[i] < 0 || lengths[i] > t_max) return -1;
    if (c > 4096) return -1;
    int hw = (int)std::thread::hardware_concurrency();
    if (threads <= 0 || threads > hw) threads = hw;
    threads = std::min(threads, n);
    std::atomic<int> next(0);
    auto worker = [&]() {
        thread_local Ctx cx;
        for (int i = std::atomic_fetch_add(&next, 1); i < n; i = std::atomic_fetch_add(&next, 1))
            dec->decode_line(data + (size_t)i * t_max * c, t_max, c, lengths[i], beam_width, beam_prune_logp, token_min_logp,
                             alpha, beta, unk_score_offset, cx, out + (size_t)i * out_stride, out_stride);
    };
    std::vector<std::thread> pool;
    for (int k = 1; k < threads; k++) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    return 0;
}
}
