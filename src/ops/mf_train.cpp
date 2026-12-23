// Multiplication-free trainer. See mftrain.h; the reference is
// tools/multfree/mf2_train.py and this file follows it step by step.
//
// Arithmetic: adds, subtracts, shifts, compares and selects. The matrix
// products run on gemm_rr_lut, gemm_ternary and gemm_pow2_outer, which have
// no multiply instruction. (Index arithmetic in loops may compile to scalar
// imul; no training value goes through a multiply.)

#include "softaccelnpu/mftrain.h"
#include "softaccelnpu/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace softaccelnpu {
namespace mf {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

inline uint32_t xorshift32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
// Arithmetic right shift (floor), well defined for negative values.
inline int32_t asr(int32_t x, int s) { return x >= 0 ? x >> s : ~((~x) >> s); }
// Left shift through unsigned arithmetic (a left shift of a negative int is
// undefined in C++17); exact while the result fits in int32.
inline int32_t shl(int32_t x, int s) { return static_cast<int32_t>(static_cast<uint32_t>(x) << s); }
inline int msb(uint64_t a) { return a ? 63 - __builtin_clzll(a) : 0; }
// Right shift that brings max |v| below 2^bits (shift_normalize in mf_ops.py).
inline int norm_shift(uint64_t maxabs, int bits) { return maxabs ? std::max(msb(maxabs) - bits + 1, 0) : 0; }
// Leading NAF digit of g as a power-of-two code: e = msb(|g| + |g| / 2).
inline int8_t pow2_code(int32_t g) {
    if (g == 0) return 0;
    const uint32_t a = g > 0 ? static_cast<uint32_t>(g) : static_cast<uint32_t>(-g);
    const int e = msb(a + (a >> 1));
    return static_cast<int8_t>(g > 0 ? e + 1 : -(e + 1));
}

// max |v| over v, threaded and vectorized (abs, max).
uint32_t max_abs(const int32_t* v, size_t n) {
    std::atomic<uint32_t> best{0};
    parallel_for_if(n >= (size_t{1} << 17), n, [&](size_t i0, size_t i1) {
        __m256i m = _mm256_setzero_si256();
        size_t i = i0;
        for (; i + 8 <= i1; i += 8)
            m = _mm256_max_epu32(m, _mm256_abs_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i))));
        alignas(32) uint32_t t[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(t), m);
        uint32_t r = 0;
        for (int j = 0; j < 8; ++j) r = std::max(r, t[j]);
        for (; i < i1; ++i) r = std::max(r, static_cast<uint32_t>(v[i] < 0 ? -v[i] : v[i]));
        uint32_t cur = best.load();
        while (r > cur && !best.compare_exchange_weak(cur, r)) {
        }
    });
    return best.load();
}

// Sign-of-momentum update on 8 weights per step (int32 lanes): the same
// arithmetic as the scalar loop, written with shifts, compares and adds.
void lion_update_avx2(const int32_t* gw, int16_t* Lp, int16_t* Mp, const int8_t* Wp, size_t i0, size_t i1, int s,
                      int ms, int b1, int lr, int clip, int thr, int ds) {
    const __m256i zero = _mm256_setzero_si256(), step = _mm256_set1_epi32(1 << lr);
    const __m256i vclip = _mm256_set1_epi32(clip), vnclip = _mm256_set1_epi32(-clip), vthr = _mm256_set1_epi32(thr);
    const __m128i cs = _mm_cvtsi32_si128(s), cms = _mm_cvtsi32_si128(ms), cb1 = _mm_cvtsi32_si128(b1),
                  cds = _mm_cvtsi32_si128(ds);
    size_t i = i0;
    for (; i + 8 <= i1; i += 8) {
        const __m256i g = _mm256_sra_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gw + i)), cs);
        const __m256i m0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(Mp + i)));
        __m256i L = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(Lp + i)));
        const __m256i c = _mm256_add_epi32(_mm256_sub_epi32(_mm256_sll_epi32(m0, cb1), m0), _mm256_sll_epi32(g, cms));
        L = _mm256_sub_epi32(L, _mm256_and_si256(_mm256_cmpgt_epi32(c, zero), step));
        L = _mm256_add_epi32(L, _mm256_and_si256(_mm256_cmpgt_epi32(zero, c), step));
        const __m256i m = _mm256_add_epi32(_mm256_sub_epi32(m0, _mm256_sra_epi32(m0, cms)), g);
        L = _mm256_min_epi32(_mm256_max_epi32(L, vnclip), vclip);
        if (ds > 0) {
            const __m256i w = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(Wp + i)));
            const __m256i dropped = _mm256_and_si256(_mm256_cmpeq_epi32(w, zero),
                                                     _mm256_cmpgt_epi32(_mm256_abs_epi32(L), vthr));
            L = _mm256_sub_epi32(L, _mm256_and_si256(_mm256_sra_epi32(L, cds), dropped));
        }
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(L, m), 0xD8);  // L0..7, m0..7
        _mm_storeu_si128(reinterpret_cast<__m128i*>(Lp + i), _mm256_castsi256_si128(packed));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(Mp + i), _mm256_extracti128_si256(packed, 1));
    }
    for (; i < i1; ++i) {
        const int32_t g = asr(gw[i], s), m0 = Mp[i];
        int32_t L = Lp[i];
        const int32_t c = shl(m0, b1) - m0 + shl(g, ms);
        L -= shl((c > 0) - (c < 0), lr);
        Mp[i] = static_cast<int16_t>(m0 - asr(m0, ms) + g);
        L = std::min(std::max(L, -clip), clip);
        if (ds > 0 && Wp[i] == 0 && (L > thr || L < -thr)) L -= asr(L, ds);
        Lp[i] = static_cast<int16_t>(L);
    }
}

std::vector<uint32_t> init_state(size_t n, uint32_t seed) {
    std::vector<uint32_t> s(n ? n : 1);
    for (size_t i = 0; i < s.size(); ++i) {
        uint32_t x = static_cast<uint32_t>(i + 1) + seed;
        for (int r = 0; r < 4; ++r) x = xorshift32(x);
        s[i] = x;
    }
    return s;
}

void project_ternary(const std::vector<int16_t>& L, int thr, std::vector<int8_t>& W) {
    W.resize(L.size());
    const int16_t* l = L.data();
    int8_t* w = W.data();
    parallel_for_if(L.size() >= (size_t{1} << 17), L.size(), [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) w[i] = static_cast<int8_t>((l[i] > thr) - (l[i] < -thr));
    });
}

uint32_t read_u32(std::istream& in) {
    unsigned char b[4];
    in.read(reinterpret_cast<char*>(b), 4);
    return uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
}
void write_u32(std::ostream& out, uint32_t v) {
    const unsigned char b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    out.write(reinterpret_cast<const char*>(b), 4);
}

}  // namespace

Dataset load_dataset(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open dataset " + path);
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "SANPUDS1", 8) != 0) throw std::runtime_error("not a SANPUDS1 dataset: " + path);
    Dataset d;
    d.n = read_u32(in);
    d.d = read_u32(in);
    d.classes = read_u32(in);
    d.x.resize(d.n * d.d);
    d.y.resize(d.n);
    in.read(reinterpret_cast<char*>(d.x.data()), static_cast<std::streamsize>(d.x.size()));
    in.read(reinterpret_cast<char*>(d.y.data()), static_cast<std::streamsize>(d.y.size()));
    if (!in) throw std::runtime_error("truncated dataset " + path);
    for (uint8_t y : d.y)
        if (y >= d.classes) throw std::runtime_error("label out of range in " + path);
    return d;
}

void save_dataset(const Dataset& data, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    out.write("SANPUDS1", 8);
    write_u32(out, static_cast<uint32_t>(data.n));
    write_u32(out, static_cast<uint32_t>(data.d));
    write_u32(out, static_cast<uint32_t>(data.classes));
    out.write(reinterpret_cast<const char*>(data.x.data()), static_cast<std::streamsize>(data.x.size()));
    out.write(reinterpret_cast<const char*>(data.y.data()), static_cast<std::streamsize>(data.y.size()));
    if (!out) throw std::runtime_error("cannot write dataset " + path);
}

namespace {
// Shared by both weight codes: sign-of-momentum steps of 2^4, momentum decay
// 1 - 2^-6, 7-bit update gradients, leaky ReLU with slope 2^-3.
Config base_config(const std::vector<size_t>& sizes) {
    Config c;
    c.sizes = sizes;
    c.optimizer = 1;
    c.mom_shift = 6;
    c.lion_b1 = 3;
    c.lr_shift = 4;
    c.ubits = 7;
    c.leak_shift = 3;
    c.thr = 512;
    return c;
}
}  // namespace

Config rr_config(const std::vector<size_t>& sizes) {
    Config c = base_config(sizes);
    c.code = WeightCode::RR;
    c.drop_shift = 7;
    return c;
}

Config ternary_config(const std::vector<size_t>& sizes) {
    Config c = base_config(sizes);
    c.code = WeightCode::Ternary;
    c.drop_shift = 0;
    return c;
}

Trainer::Trainer(const Config& cfg, const Dataset& train) : cfg_(cfg) {
    if (cfg.sizes.size() < 2 || cfg.sizes.front() != train.d || cfg.sizes.back() != train.classes)
        throw std::invalid_argument("Trainer: sizes must start with the feature count and end with the class count");
    // Shift counts must be in range (a negative or too large shift is
    // undefined), activations must fit the int8 kernels (|x| <= 63 for the
    // RR lookup tables), gradients int8, latent weights int16.
    auto in = [](int v, int lo, int hi) { return v >= lo && v <= hi; };
    if (!in(cfg.batch, 1, 1 << 24) || !in(cfg.abits, 1, cfg.code == WeightCode::RR ? 6 : 7) || !in(cfg.gbits, 1, 7) ||
        !in(cfg.ubits, 1, 15) || !in(cfg.latent_bits, 1, 15) || !in(cfg.lr_shift, 0, 14) || !in(cfg.thr, 0, 32767) ||
        !in(cfg.clip, 1, 32767) || !in(cfg.drop_shift, 0, 15) || !in(cfg.leak_shift, 0, 15) ||
        !in(cfg.optimizer, 0, 1) || !in(cfg.lion_b1, 0, 15) || !in(cfg.mom_shift, 0, 15) ||
        !in(cfg.mean_shift, 0, cfg.abits))
        throw std::invalid_argument("Trainer: a Config field is out of range (see mftrain.h)");
    const size_t nl = cfg.sizes.size() - 1;
    layers_.resize(nl);
    for (size_t l = 0; l < nl; ++l) {
        Layer& ly = layers_[l];
        ly.I = cfg.sizes[l];
        ly.J = cfg.sizes[l + 1];
        const auto st = init_state(ly.I * ly.J, static_cast<uint32_t>(cfg.seed + static_cast<int>(l)));
        const uint32_t mask = (1u << cfg.latent_bits) - 1;
        ly.L.resize(ly.I * ly.J);
        for (size_t i = 0; i < ly.L.size(); ++i)
            ly.L[i] = static_cast<int16_t>(static_cast<int32_t>(st[i] & mask) - (1 << (cfg.latent_bits - 1)));
        ly.M.assign(ly.L.size(), 0);
    }
    shuffle_.resize(train.n);
    for (size_t i = 0; i < train.n; ++i) shuffle_[i] = static_cast<uint32_t>(i + 1) + static_cast<uint32_t>(cfg.seed);
    uint8_t mx = 0;
    for (uint8_t v : train.x) mx = std::max(mx, v);
    input_shift_ = norm_shift(mx, cfg.abits);
}

void Trainer::project_all() {
    for (Layer& ly : layers_) {
        if (cfg_.code == WeightCode::RR) {
            ly.W.resize(ly.L.size());
            fast::project_rr(ly.L.data(), ly.I, ly.J, cfg_.thr, ly.W.data());
            fast::repack_rr_weights(ly.W.data(), ly.I, ly.J, ly.J, ly.P);
        } else {
            project_ternary(ly.L, cfg_.thr, ly.W);
        }
    }
}

void Trainer::forward(size_t B, const int8_t* x0, std::vector<std::vector<int8_t>>& acts,
                      std::vector<std::vector<int32_t>>& pre) const {
    const size_t nl = layers_.size();
    acts.resize(nl + 1);
    pre.resize(nl);
    acts[0].assign(x0, x0 + B * layers_[0].I);
    for (size_t l = 0; l < nl; ++l) {
        const Layer& ly = layers_[l];
        pre[l].resize(B * ly.J);
        if (cfg_.code == WeightCode::RR)
            fast::gemm_rr_lut(B, acts[l].data(), ly.I, ly.P, pre[l].data(), ly.J);
        else
            fast::gemm_ternary(B, ly.J, ly.I, acts[l].data(), ly.I, ly.W.data(), ly.J, pre[l].data(), ly.J);
        if (l + 1 == nl) break;
        auto& a = acts[l + 1];
        a.resize(B * ly.J);
        const int leak = cfg_.leak_shift;
        if (cfg_.mean_shift > 0) {
            // Mean-based shift with saturation (Config::mean_shift).
            uint64_t sum = 0;
            for (int32_t z : pre[l]) {
                const int32_t h = z > 0 ? z : (leak ? asr(z, leak) : 0);
                sum += static_cast<uint32_t>(h < 0 ? -h : h);
            }
            const int s = sum ? std::max(msb(sum) - msb(a.size()) - cfg_.mean_shift, 0) : 0;
            const int32_t amax = (1 << cfg_.abits) - 1;
            for (size_t i = 0; i < a.size(); ++i) {
                const int32_t z = pre[l][i];
                const int32_t h = asr(z > 0 ? z : (leak ? asr(z, leak) : 0), s);
                a[i] = static_cast<int8_t>(std::min(std::max(h, -amax), amax));
            }
        } else if (leak == 0) {
            int32_t mx = 0;
            for (int32_t z : pre[l]) mx = std::max(mx, z);
            const int s = norm_shift(static_cast<uint64_t>(mx), cfg_.abits);
            for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<int8_t>(pre[l][i] > 0 ? pre[l][i] >> s : 0);
        } else {
            uint32_t mx = 0;
            for (int32_t z : pre[l]) {
                const int32_t h = z > 0 ? z : asr(z, leak);
                mx = std::max(mx, static_cast<uint32_t>(h < 0 ? -h : h));
            }
            const int s = norm_shift(mx, cfg_.abits);
            for (size_t i = 0; i < a.size(); ++i) {
                const int32_t z = pre[l][i];
                a[i] = static_cast<int8_t>(asr(z > 0 ? z : asr(z, leak), s));
            }
        }
    }
}

void Trainer::train_epoch(const Dataset& train) {
    const size_t n = train.n, d = train.d, nl = layers_.size(), C = train.classes;
    for (auto& s : shuffle_) s = xorshift32(s);
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return shuffle_[a] < shuffle_[b]; });

    std::vector<int8_t> x0, G, Gnext, codes;
    std::vector<int32_t> gW, gx;
    std::vector<std::vector<int8_t>> acts;
    std::vector<std::vector<int32_t>> pre;
    const size_t batch = static_cast<size_t>(cfg_.batch);
    for (size_t start = 0; start < n; start += batch) {
        const size_t B = std::min(batch, n - start);
        auto t0 = Clock::now();
        project_all();
        times_.weights_ms += ms_since(t0);

        t0 = Clock::now();
        x0.resize(B * d);
        for (size_t b = 0; b < B; ++b) {
            const uint8_t* src = train.x.data() + static_cast<size_t>(order[start + b]) * d;
            for (size_t k = 0; k < d; ++k) x0[b * d + k] = static_cast<int8_t>(src[k] >> input_shift_);
        }
        forward(B, x0.data(), acts, pre);
        times_.forward_ms += ms_since(t0);

        t0 = Clock::now();
        // Multiclass hinge loss gradient, as hinge_grad in mf2_train.py.
        const std::vector<int32_t>& sc = pre[nl - 1];
        int32_t lo = sc[0];
        uint32_t maxabs = 0;
        for (int32_t v : sc) {
            lo = std::min(lo, v);
            maxabs = std::max(maxabs, static_cast<uint32_t>(v < 0 ? -v : v));
        }
        const int64_t margin = (maxabs >> 3) + 1;
        G.assign(B * C, 0);
        for (size_t b = 0; b < B; ++b) {
            const size_t y = train.y[order[start + b]];
            const int32_t* row = sc.data() + b * C;
            size_t jstar = 0;
            int64_t top = INT64_MIN;
            for (size_t j = 0; j < C; ++j) {
                const int64_t w = j == y ? int64_t(lo) - 1 : row[j];
                if (w > top) {
                    top = w;
                    jstar = j;
                }
            }
            if (top + margin > row[y]) {
                G[b * C + jstar] = 1;
                G[b * C + y] = -1;
            }
        }
        double bw = ms_since(t0), up = 0;
        for (size_t l = nl; l-- > 0;) {
            Layer& ly = layers_[l];
            const size_t I = ly.I, J = ly.J;
            t0 = Clock::now();
            codes.resize(B * J);
            for (size_t i = 0; i < codes.size(); ++i) codes[i] = pow2_code(G[i]);
            gW.resize(I * J);
            fast::gemm_pow2_outer(B, I, J, acts[l].data(), I, codes.data(), J, gW.data(), J);
            if (l > 0) {
                gx.resize(B * I);
                fast::gemm_ternary_bt(B, I, J, G.data(), J, ly.W.data(), J, gx.data(), I);
                const std::vector<int32_t>& z = pre[l - 1];
                uint32_t mg = 0;
                const int leak = cfg_.leak_shift;
                for (size_t i = 0; i < gx.size(); ++i) {
                    if (z[i] <= 0) gx[i] = leak ? asr(gx[i], leak) : 0;
                    mg = std::max(mg, static_cast<uint32_t>(gx[i] < 0 ? -gx[i] : gx[i]));
                }
                const int s = norm_shift(mg, cfg_.gbits);
                Gnext.resize(gx.size());
                for (size_t i = 0; i < gx.size(); ++i) Gnext[i] = static_cast<int8_t>(asr(gx[i], s));
            }
            bw += ms_since(t0);

            t0 = Clock::now();
            const int s = norm_shift(max_abs(gW.data(), gW.size()), cfg_.ubits);
            const int thr = cfg_.thr, clip = cfg_.clip, lr = cfg_.lr_shift, ds = cfg_.drop_shift;
            const int ms = cfg_.mom_shift, b1 = cfg_.lion_b1, opt = cfg_.optimizer;
            const int32_t* gw = gW.data();
            int16_t* Lp = ly.L.data();
            int16_t* Mp = ly.M.data();
            const int8_t* Wp = ly.W.data();
            parallel_for_if(gW.size() >= (size_t{1} << 16), gW.size(), [&](size_t i0, size_t i1) {
                if (opt == 1) {
                    lion_update_avx2(gw, Lp, Mp, Wp, i0, i1, s, ms, b1, lr, clip, thr, ds);
                    return;
                }
                for (size_t i = i0; i < i1; ++i) {
                    const int32_t g = asr(gw[i], s);
                    const int32_t m0 = Mp[i];
                    int32_t L = Lp[i];
                    if (opt == 0) {
                        const int32_t m = m0 - asr(m0, ms) + g;
                        Mp[i] = static_cast<int16_t>(m);
                        L -= asr(m, lr);
                    } else {
                        const int32_t c = shl(m0, b1) - m0 + shl(g, ms);
                        L -= shl((c > 0) - (c < 0), lr);
                        Mp[i] = static_cast<int16_t>(m0 - asr(m0, ms) + g);
                    }
                    L = std::min(std::max(L, -clip), clip);
                    if (ds > 0 && Wp[i] == 0 && (L > thr || L < -thr)) L -= asr(L, ds);
                    Lp[i] = static_cast<int16_t>(L);
                }
            });
            up += ms_since(t0);
            if (l > 0) G.swap(Gnext);
        }
        times_.backward_ms += bw;
        times_.update_ms += up;
    }
}

std::vector<Trainer::LayerStats> Trainer::stats(const Dataset& data) const {
    Trainer t = *this;
    t.project_all();
    std::vector<int8_t> x0(data.n * data.d);
    for (size_t i = 0; i < x0.size(); ++i) x0[i] = static_cast<int8_t>(data.x[i] >> input_shift_);
    std::vector<std::vector<int8_t>> acts;
    std::vector<std::vector<int32_t>> pre;
    t.forward(data.n, x0.data(), acts, pre);
    std::vector<LayerStats> out(layers_.size());
    for (size_t l = 0; l < layers_.size(); ++l) {
        const size_t J = layers_[l].J;
        size_t nz = 0;
        for (int8_t w : t.layers_[l].W) nz += w != 0;
        out[l].density = static_cast<double>(nz) / static_cast<double>(t.layers_[l].W.size());
        if (l + 1 == layers_.size()) break;
        size_t dead = 0, zeros = 0;
        double sum = 0;
        for (size_t j = 0; j < J; ++j) {
            bool active = false;
            for (size_t b = 0; b < data.n; ++b) active |= pre[l][b * J + j] > 0;
            dead += !active;
        }
        for (int8_t a : acts[l + 1]) {
            zeros += a == 0;
            sum += a;
        }
        int32_t mx = 0;
        for (int32_t z : pre[l]) mx = std::max(mx, z);
        out[l].shift = norm_shift(static_cast<uint64_t>(mx), cfg_.abits);
        out[l].dead = static_cast<double>(dead) / static_cast<double>(J);
        out[l].zero_acts = static_cast<double>(zeros) / static_cast<double>(acts[l + 1].size());
        out[l].mean_act = sum / static_cast<double>(acts[l + 1].size());
    }
    return out;
}

std::vector<int8_t> Trainer::weights(size_t layer) const {
    const Layer& ly = layers_[layer];
    std::vector<int8_t> W(ly.L.size());
    if (cfg_.code == WeightCode::RR)
        fast::project_rr(ly.L.data(), ly.I, ly.J, cfg_.thr, W.data());
    else
        project_ternary(ly.L, cfg_.thr, W);
    return W;
}

size_t Trainer::count_correct(const Dataset& data) const {
    Trainer t = *this;  // project the current latent weights without touching training state
    t.project_all();
    std::vector<int8_t> x0(data.n * data.d);
    for (size_t i = 0; i < x0.size(); ++i) x0[i] = static_cast<int8_t>(data.x[i] >> input_shift_);
    std::vector<std::vector<int8_t>> acts;
    std::vector<std::vector<int32_t>> pre;
    t.forward(data.n, x0.data(), acts, pre);
    const std::vector<int32_t>& sc = pre.back();
    size_t correct = 0;
    for (size_t b = 0; b < data.n; ++b) {
        const int32_t* row = sc.data() + b * data.classes;
        size_t best = 0;
        for (size_t j = 1; j < data.classes; ++j)
            if (row[j] > row[best]) best = j;
        correct += best == data.y[b];
    }
    return correct;
}

}  // namespace mf
}  // namespace softaccelnpu
