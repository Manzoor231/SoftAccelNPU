#pragma once

// Native training for small networks (MLPs) on this NPU's kernels.
//
// Trainer: multiplication-free training. Integer latent weights (int16),
// ternary or Rogers-Ramanujan gap weights (RR weights, see fastgemm.h),
// 6-bit activations, hinge loss, shift-only momentum. Every matrix product
// runs on a kernel with no multiply instruction:
//   forward   Z = X W           gemm_rr_lut (RR) or gemm_ternary (ternary)
//   input gr. dX = G W^T         gemm_ternary
//   weight gr. dW = X^T pow2(G)  gemm_pow2_outer, G rounded to its leading
//                                NAF digit (one signed power of two)
// The arithmetic matches tools/multfree/mf2_train.py bit for bit
// (tools/multfree/check_cpp_matches.py checks this).
//
// FloatTrainer: the FP32 baseline on fast::sgemm (SGD with momentum and
// hinge loss, or Adam with cross-entropy), same network and batches.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "softaccelnpu/fastgemm.h"

namespace softaccelnpu {
namespace mf {

struct Dataset {
    size_t n = 0, d = 0, classes = 0;
    std::vector<uint8_t> x;  // n x d, row-major
    std::vector<uint8_t> y;  // n labels in [0, classes)
};

// File format: 8 bytes "SANPUDS1", then uint32 n, d, classes (little
// endian), n * d feature bytes, n label bytes. Throws std::runtime_error.
Dataset load_dataset(const std::string& path);
void save_dataset(const Dataset& data, const std::string& path);

enum class WeightCode { Ternary, RR };

struct Config {
    std::vector<size_t> sizes;  // sizes[0] = features, back() = classes
    WeightCode code = WeightCode::RR;
    int batch = 32, seed = 1;
    int lr_shift = 4, thr = 256, clip = 4096, drop_shift = 3;
    int abits = 6, gbits = 7, ubits = 9, latent_bits = 12;
    // Leaky ReLU: a negative pre-activation z passes as z >> leak_shift
    // (forward and backward). 0 is plain ReLU.
    int leak_shift = 0;
    // Optimizer. 0: momentum, L -= M >> lr_shift. 1: sign of momentum (as in
    // the Lion optimizer): c = (2^b1 - 1) M + 2^mom_shift g, L -= sign(c) << lr_shift,
    // M = M - (M >> mom_shift) + g. Steps have a fixed size, so they do not
    // depend on how the gradient is scaled.
    int optimizer = 0;
    int lion_b1 = 3, mom_shift = 3;
    // Hidden activation scaling. 0: shift so the largest |h| fits abits.
    // m > 0: shift so the mean |h| is about 2^m (mean estimated as
    // 2^(msb(sum |h|) - msb(count)), shifts only), then saturate at
    // +-(2^abits - 1). Uses more of the 6 bits for typical values. On MNIST
    // mean_shift 4 (with ubits 9) was best on validation; on digits it was
    // not, so the default configs keep 0 (docs/math_review.md section 8).
    int mean_shift = 0;
    // Trainer throws std::invalid_argument unless: abits 1..6 for RR (1..7
    // ternary), gbits 1..7, ubits and latent_bits 1..15, lr_shift 0..14,
    // thr 0..32767, clip 1..32767, the other shifts 0..15, optimizer 0 or 1.
};

// Configurations chosen on a validation split (docs/math_review.md 7).
Config rr_config(const std::vector<size_t>& sizes);
Config ternary_config(const std::vector<size_t>& sizes);

struct PhaseTimes {
    double weights_ms = 0;   // projection, packing, transpose
    double forward_ms = 0;
    double backward_ms = 0;  // dW and dX products, rounding
    double update_ms = 0;
};

class Trainer {
public:
    Trainer(const Config& cfg, const Dataset& train);
    void train_epoch(const Dataset& train);
    // Whole set as one batch, as the reference does (activation shifts use
    // the maximum over the set).
    size_t count_correct(const Dataset& data) const;
    const std::vector<int16_t>& latent(size_t layer) const { return layers_[layer].L; }
    std::vector<int8_t> weights(size_t layer) const;
    size_t layers() const { return layers_.size(); }
    int input_shift() const { return input_shift_; }
    const PhaseTimes& times() const { return times_; }
    // Step size 2^lr_shift; lowering it by one halves the step (a learning
    // rate schedule that needs no multiply).
    int lr_shift() const { return cfg_.lr_shift; }
    void set_lr_shift(int s) { cfg_.lr_shift = s < 0 ? 0 : (s > 14 ? 14 : s); }
    // Per layer on a data set: share of hidden units that are never active,
    // share of zero activations after the shift, mean activation (0..63),
    // and weight density. For diagnosing training.
    struct LayerStats { double dead = 0, zero_acts = 0, mean_act = 0, density = 0; int shift = 0; };
    std::vector<LayerStats> stats(const Dataset& data) const;
    // Bytes per weight kept between steps (latent + momentum).
    static constexpr size_t state_bytes_per_weight() { return 4; }

private:
    struct Layer {
        size_t I = 0, J = 0;
        std::vector<int16_t> L, M;  // latent weights and momentum, I x J
        std::vector<int8_t> W;      // projected weights
        fast::RRWeights P;
    };
    void project_all();
    void forward(size_t B, const int8_t* x0, std::vector<std::vector<int8_t>>& acts,
                 std::vector<std::vector<int32_t>>& pre) const;
    Config cfg_;
    std::vector<Layer> layers_;
    std::vector<uint32_t> shuffle_;
    int input_shift_ = 0;
    PhaseTimes times_;
};

struct FloatConfig {
    std::vector<size_t> sizes;
    bool adam = true;  // true: Adam + cross-entropy; false: SGD momentum + hinge
    int batch = 32, seed = 1;
    float lr = 1e-3f;  // Adam; SGD uses 0.05 when lr is left at 1e-3
};

class FloatTrainer {
public:
    FloatTrainer(const FloatConfig& cfg, const Dataset& train);
    void train_epoch(const Dataset& train);
    size_t count_correct(const Dataset& data) const;
    double forward_backward_ms() const { return gemm_ms_; }
    // Multiplies the configured learning rate (for a step schedule).
    void set_lr_scale(float s) { lr_scale_ = s; }
    size_t state_bytes_per_weight() const { return cfg_.adam ? 12 : 8; }  // weight + moments

private:
    struct Layer {
        size_t I = 0, J = 0;
        std::vector<float> W, b, m, v;
    };
    FloatConfig cfg_;
    std::vector<Layer> layers_;
    std::vector<uint32_t> shuffle_;
    float scale_ = 1.0f, lr_scale_ = 1.0f;
    long step_ = 0;
    double gemm_ms_ = 0;
};

}  // namespace mf
}  // namespace softaccelnpu
