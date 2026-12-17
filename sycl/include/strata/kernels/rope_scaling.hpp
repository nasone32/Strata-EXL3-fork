#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cmath>

#if defined(SYCL_LANGUAGE_VERSION) || defined(__HIPCC__)
#define STRATA_ROPE_SCALING_HD 
#else
#define STRATA_ROPE_SCALING_HD
#endif

namespace strata::kernels {

enum class RopeScalingType { None, Linear, YaRN };

struct RopeKernelArgs {
    float freq_scale = 1.0f;
    float corr_low = 0.0f;
    float corr_high = 0.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
};

struct RopeScaling {
    RopeScalingType type = RopeScalingType::None;
    double freq_base = 1e7;
    double factor = 1.0;
    double freq_scale_in = 0;
    double orig_ctx = 262144;
    double ext_factor = 0;
    double attn_factor = 1.0;
    double beta_fast = 32.0;
    double beta_slow = 1.0;

    double freq_scale() const {
        if (type == RopeScalingType::None) return 1.0;
        return freq_scale_in > 0 ? freq_scale_in : 1.0 / factor;
    }

    double mscale() const {
        if (ext_factor == 0) return attn_factor;
        return attn_factor * (1.0 + 0.1 * std::log(1.0 / freq_scale()));
    }

    void corr_dims(int n_rot, double out[2]) const {
        const double start = std::floor(rope_yarn_corr_dim(n_rot, orig_ctx, beta_fast, freq_base));
        const double end = std::ceil(rope_yarn_corr_dim(n_rot, orig_ctx, beta_slow, freq_base));
        out[0] = start < 0 ? 0 : start;
        out[1] = end > (double) (n_rot - 1) ? (double) (n_rot - 1) : end;
    }

    RopeKernelArgs kernel_args(int n_rot) const {
        RopeKernelArgs a;
        if (type == RopeScalingType::None) return a;
        double cd[2];
        corr_dims(n_rot, cd);
        a.freq_scale = (float) freq_scale();
        a.corr_low = (float) cd[0];
        a.corr_high = (float) cd[1];
        a.ext_factor = (float) ext_factor;
        a.attn_factor = (float) attn_factor;
        return a;
    }

private:
    static double rope_yarn_corr_dim(int n_dims, double n_ctx_orig, double n_rot, double base) {
        return (double) n_dims * std::log(n_ctx_orig / (n_rot * 2.0 * 3.14159265358979323846)) /
               (2.0 * std::log(base));
    }
};

STRATA_ROPE_SCALING_HD inline float rope_yarn_ramp(float low, float high, int pair) {
    const float y = ((float) pair - low) / (high - low > 0.001f ? high - low : 0.001f);
    const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
    return 1.0f - clamped;
}

STRATA_ROPE_SCALING_HD inline void rope_scaled_angle(float theta_extrap, float freq_scale, float corr_low,
                                                     float corr_high, float ext_factor, float mscale_in,
                                                     int pair, float& cos_out, float& sin_out) {
    float theta = freq_scale * theta_extrap;
    float mscale = mscale_in;
    if (ext_factor != 0.0f) {
        const float ramp_mix = rope_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * sycl::log(1.0f / freq_scale);
    }
    cos_out = sycl::cos(theta) * mscale;
    sin_out = sycl::sin(theta) * mscale;
}

inline const char* rope_scaling_invalid(const RopeScaling& s) {
    if (!std::isfinite(s.freq_base) || s.freq_base <= 1.0) return "the frequency base must be a finite value above 1";
    if (s.type == RopeScalingType::None) return nullptr;
    if (!std::isfinite(s.factor) || s.factor < 1.0) return "the scaling factor must be a finite value >= 1";
    if (!std::isfinite(s.freq_scale_in) || s.freq_scale_in < 0.0)
        return "the frequency scale must be finite and positive (0 = 1/factor)";
    const double fs = s.freq_scale();
    if (!std::isfinite(fs) || fs <= 0.0) return "the resolved frequency scale must be a finite positive value";
    if (!std::isfinite(s.orig_ctx) || s.orig_ctx < 1.0) return "the original (trained) context must be finite and > 0";
    if (!std::isfinite(s.ext_factor) || s.ext_factor < 0.0) return "the YaRN ext factor must be finite and >= 0";
    if (!std::isfinite(s.attn_factor) || s.attn_factor <= 0.0) return "the attention factor must be finite and > 0";
    if (!std::isfinite(s.beta_fast) || s.beta_fast <= 0.0 || !std::isfinite(s.beta_slow) || s.beta_slow <= 0.0)
        return "the YaRN betas must be finite and > 0";
    if (!std::isfinite(s.mscale()) || s.mscale() <= 0.0) return "the resolved magnitude correction must be finite and > 0";
    return nullptr;
}

void rope_scaling_set(const RopeScaling& scaling);
const RopeScaling& rope_scaling();

}
