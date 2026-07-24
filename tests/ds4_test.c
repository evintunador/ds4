#define DS4_SERVER_TEST
#define DS4_SERVER_TEST_NO_MAIN
#include "../ds4_server.c"
#ifndef DS4_NO_GPU
#include "../ds4_gpu.h"
#include <math.h>

static ds4_engine *test_engine_fast;
static ds4_engine *test_engine_quality;

static const char *test_model_path(void) {
    const char *model_path = getenv("DS4_TEST_MODEL");
    return (model_path && model_path[0]) ? model_path : "ds4flash.gguf";
}

static bool test_env_bool(const char *name) {
    const char *v = getenv(name);
    return v && v[0] && strcmp(v, "0") != 0;
}

static uint32_t test_env_u32(const char *name) {
    const char *v = getenv(name);
    if (!v || !v[0]) return 0;
    char *end = NULL;
    unsigned long n = strtoul(v, &end, 10);
    if (end == v) return 0;
    return n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
}

static uint64_t test_env_gib(const char *name) {
    const char *v = getenv(name);
    if (!v || !v[0]) return 0;
    char *end = NULL;
    unsigned long long n = strtoull(v, &end, 10);
    if (end == v || n == 0) return 0;
    const uint64_t one_gib = 1024ull * 1024ull * 1024ull;
    if (n > UINT64_MAX / one_gib) return UINT64_MAX;
    return (uint64_t)n * one_gib;
}

static char *test_save_env(const char *name) {
    const char *value = getenv(name);
    if (!value) return NULL;
    size_t len = strlen(value);
    char *copy = malloc(len + 1);
    TEST_ASSERT(copy != NULL);
    if (!copy) return NULL;
    memcpy(copy, value, len + 1);
    return copy;
}

static void test_restore_env(const char *name, char *saved) {
    if (saved) {
        setenv(name, saved, 1);
        free(saved);
    } else {
        unsetenv(name);
    }
}

typedef struct {
    char *cold_decode;
    char *batch_selected_addr;
} test_streaming_prefill_env;

static test_streaming_prefill_env test_force_canonical_streaming_prefill(void) {
    test_streaming_prefill_env saved = {
        .cold_decode =
            test_save_env("DS4_METAL_DISABLE_STREAMING_COLD_DECODE_PREFILL"),
        .batch_selected_addr =
            test_save_env("DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR"),
    };
    if (test_env_bool("DS4_TEST_SSD_STREAMING")) {
        setenv("DS4_METAL_DISABLE_STREAMING_COLD_DECODE_PREFILL", "1", 1);
        setenv("DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR", "1", 1);
    }
    return saved;
}

static void test_restore_canonical_streaming_prefill(
        test_streaming_prefill_env saved) {
    test_restore_env("DS4_METAL_DISABLE_STREAMING_COLD_DECODE_PREFILL",
                     saved.cold_decode);
    test_restore_env("DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR",
                     saved.batch_selected_addr);
}

static ds4_engine *test_open_engine(bool quality) {
    ds4_engine *engine = NULL;
    /* DS4_TEST_MTP loads the MTP head on the fast engine so the speculative
     * verify regression can reuse it; draft=4 hits the multi-row verify path. */
    const char *mtp = getenv("DS4_TEST_MTP");
    ds4_engine_options opt = {
        .model_path = test_model_path(),
#ifdef __APPLE__
        .backend = DS4_BACKEND_METAL,
#else
        .backend = DS4_BACKEND_CUDA,
#endif
        .quality = quality,
        .ssd_streaming = test_env_bool("DS4_TEST_SSD_STREAMING"),
        .ssd_streaming_cold = test_env_bool("DS4_TEST_SSD_STREAMING_COLD"),
        .ssd_streaming_cache_experts =
            test_env_u32("DS4_TEST_SSD_STREAMING_CACHE_EXPERTS"),
        .ssd_streaming_cache_bytes =
            test_env_gib("DS4_TEST_SSD_STREAMING_CACHE_GB"),
        .ssd_streaming_preload_experts =
            test_env_u32("DS4_TEST_SSD_STREAMING_PRELOAD_EXPERTS"),
        .mtp_path = (mtp && mtp[0] && !quality) ? mtp : NULL,
        .mtp_draft_tokens = (mtp && mtp[0] && !quality) ? 4 : 0,
    };
    TEST_ASSERT(ds4_engine_open(&engine, &opt) == 0);
    return engine;
}

static ds4_engine *test_get_engine(bool quality) {
    ds4_engine **slot = quality ? &test_engine_quality : &test_engine_fast;
    if (*slot) return *slot;

    *slot = test_open_engine(quality);
    return *slot;
}

static void test_close_engines(void) {
    ds4_engine_close(test_engine_fast);
    ds4_engine_close(test_engine_quality);
    test_engine_fast = NULL;
    test_engine_quality = NULL;
}

static void test_close_engine(bool quality) {
    ds4_engine **slot = quality ? &test_engine_quality : &test_engine_fast;
    ds4_engine_close(*slot);
    *slot = NULL;
}

static uint64_t test_round_up_u64(uint64_t n, uint64_t align) {
    return (n + align - 1) & ~(align - 1);
}

static uint16_t test_float_to_f16(float f) {
    union {
        float f;
        uint32_t u;
    } v = { .f = f };

    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = v.u & 0x7fffffu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half_mant++;
        return (uint16_t)(sign | half_mant);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);

    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000u) half++;
    return (uint16_t)half;
}

static float test_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void test_fill_q8_0_weights(uint8_t *weights,
                                   uint32_t in_dim,
                                   uint32_t out_dim) {
    const uint32_t blocks = in_dim / 32u;
    const uint64_t row_bytes = (uint64_t)blocks * 34u;
    for (uint32_t o = 0; o < out_dim; o++) {
        uint8_t *row = weights + (uint64_t)o * row_bytes;
        for (uint32_t b = 0; b < blocks; b++) {
            float vals[32];
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32; i++) {
                const uint32_t k = b * 32u + i;
                const int v = (int)((o * 17u + k * 23u + (o ^ k) * 3u) % 67u) - 33;
                vals[i] = (float)v / 96.0f;
                float av = fabsf(vals[i]);
                if (av > amax) amax = av;
            }
            const uint16_t scale_bits = test_float_to_f16(amax / 127.0f);
            const float scale = test_f16_to_f32(scale_bits);
            memcpy(row + b * 34u, &scale_bits, sizeof(scale_bits));
            int8_t *qs = (int8_t *)(row + b * 34u + 2u);
            for (uint32_t i = 0; i < 32; i++) {
                int q = scale != 0.0f ? (int)lrintf(vals[i] / scale) : 0;
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                qs[i] = (int8_t)q;
            }
        }
    }
}

static void test_metal_f16_matvec_fast_nr0_4(void) {
    /*
     * This is the short regression for the long-context repetition failure.
     * Decode uses one-token F16 matvecs for several DS4 projections; the fast
     * nr0=4 variant must be numerically equivalent to the plain kernel.
     */
    const uint32_t in_dim = 4096;
    const uint32_t out_dim = 512;
    const uint64_t weight_bytes = (uint64_t)in_dim * out_dim * sizeof(uint16_t);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;

    uint16_t *weights = weights_raw;
    memset(weights, 0, (size_t)weight_alloc);
    for (uint32_t o = 0; o < out_dim; o++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            float w = (float)((int)((o * 3u + i * 5u) % 23u) - 11) / 64.0f;
            weights[(uint64_t)o * in_dim + i] = test_float_to_f16(w);
        }
    }

    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    TEST_ASSERT(x != NULL);
    TEST_ASSERT(out != NULL);
    if (!x || !out) {
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    float *x_host = malloc((size_t)in_dim * sizeof(float));
    float *out_host = malloc((size_t)out_dim * sizeof(float));
    TEST_ASSERT(x_host != NULL);
    TEST_ASSERT(out_host != NULL);
    if (!x_host || !out_host) {
        free(x_host);
        free(out_host);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    for (uint32_t i = 0; i < in_dim; i++) {
        x_host[i] = (float)((int)(i % 31u) - 15) / 32.0f;
    }

    TEST_ASSERT(ds4_gpu_tensor_write(x, 0, x_host, (uint64_t)in_dim * sizeof(float)) != 0);
    TEST_ASSERT(ds4_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    ds4_gpu_set_quality(false);
    TEST_ASSERT(ds4_gpu_matmul_f16_tensor(out, weights_raw, weight_alloc, 0,
                                            in_dim, out_dim, x, 1) != 0);
    TEST_ASSERT(ds4_gpu_tensor_read(out, 0, out_host, (uint64_t)out_dim * sizeof(float)) != 0);

    float max_abs = 0.0f;
    for (uint32_t o = 0; o < out_dim; o++) {
        float ref = 0.0f;
        for (uint32_t i = 0; i < in_dim; i++) {
            float w = (float)((int)((o * 3u + i * 5u) % 23u) - 11) / 64.0f;
            ref += w * x_host[i];
        }
        float err = fabsf(out_host[o] - ref);
        if (err > max_abs) max_abs = err;
    }
    TEST_ASSERT(max_abs < 0.02f);

    free(x_host);
    free(out_host);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(weights_raw);
}

static void test_metal_f16_prefill_matmul(void) {
    const uint32_t in_dim = 128;
    const uint32_t out_dim = 64;
    const uint32_t n_tok = 128;
    const uint64_t weight_bytes = (uint64_t)out_dim * in_dim * sizeof(uint16_t);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;

    uint16_t *weights = weights_raw;
    memset(weights, 0, (size_t)weight_alloc);
    for (uint32_t o = 0; o < out_dim; o++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            const int v = (int)((o * 11u + i * 13u + (o ^ i) * 5u) % 61u) - 30;
            weights[(uint64_t)o * in_dim + i] = test_float_to_f16((float)v / 96.0f);
        }
    }

    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    TEST_ASSERT(x != NULL);
    TEST_ASSERT(out != NULL);
    if (!x || !out) {
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    float *x_host = malloc((size_t)x_bytes);
    float *out_host = malloc((size_t)out_bytes);
    TEST_ASSERT(x_host != NULL);
    TEST_ASSERT(out_host != NULL);
    if (!x_host || !out_host) {
        free(x_host);
        free(out_host);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            const int v = (int)((t * 7u + i * 17u + (t ^ i) * 3u) % 73u) - 36;
            x_host[(uint64_t)t * in_dim + i] = (float)v / 80.0f;
        }
    }
    for (uint32_t i = 0; i < n_tok * out_dim; i++) {
        out_host[i] = 12345.0f;
    }

    TEST_ASSERT(ds4_gpu_tensor_write(x, 0, x_host, x_bytes) != 0);
    TEST_ASSERT(ds4_gpu_tensor_write(out, 0, out_host, out_bytes) != 0);
    TEST_ASSERT(ds4_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    ds4_gpu_set_quality(false);
    TEST_ASSERT(ds4_gpu_matmul_f16_tensor(out, weights_raw, weight_alloc, 0,
                                          in_dim, out_dim, x, n_tok) != 0);
    TEST_ASSERT(ds4_gpu_tensor_read(out, 0, out_host, out_bytes) != 0);

    float max_abs = 0.0f;
    float rms = 0.0f;
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t o = 0; o < out_dim; o++) {
            float ref = 0.0f;
            for (uint32_t i = 0; i < in_dim; i++) {
                ref += test_f16_to_f32(weights[(uint64_t)o * in_dim + i]) *
                       x_host[(uint64_t)t * in_dim + i];
            }
            const float got = out_host[(uint64_t)t * out_dim + o];
            TEST_ASSERT(isfinite(got));
            const float err = fabsf(got - ref);
            if (err > max_abs) max_abs = err;
            rms += err * err;
        }
    }
    rms = sqrtf(rms / (float)(n_tok * out_dim));
    TEST_ASSERT(max_abs < 0.08f);
    TEST_ASSERT(rms < 0.02f);

    free(x_host);
    free(out_host);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(weights_raw);
}

static void test_metal_q8_0_prefill_matmul(void) {
    const uint32_t in_dim = 128;
    const uint32_t out_dim = 64;
    const uint32_t n_tok = 128;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u;
    const uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * out_dim * sizeof(float);

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;

    uint8_t *weights = weights_raw;
    memset(weights, 0, (size_t)weight_alloc);
    test_fill_q8_0_weights(weights, in_dim, out_dim);

    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(x_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    TEST_ASSERT(x != NULL);
    TEST_ASSERT(out != NULL);
    if (!x || !out) {
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    float *x_host = malloc((size_t)x_bytes);
    float *out_host = malloc((size_t)out_bytes);
    TEST_ASSERT(x_host != NULL);
    TEST_ASSERT(out_host != NULL);
    if (!x_host || !out_host) {
        free(x_host);
        free(out_host);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            const int v = (int)((t * 19u + i * 7u + (t ^ i)) % 71u) - 35;
            x_host[(uint64_t)t * in_dim + i] = (float)v / 80.0f;
        }
    }
    for (uint32_t i = 0; i < n_tok * out_dim; i++) {
        out_host[i] = 12345.0f;
    }

    TEST_ASSERT(ds4_gpu_tensor_write(x, 0, x_host, x_bytes) != 0);
    TEST_ASSERT(ds4_gpu_tensor_write(out, 0, out_host, out_bytes) != 0);
    TEST_ASSERT(ds4_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    ds4_gpu_set_quality(false);
    TEST_ASSERT(ds4_gpu_matmul_q8_0_tensor(out, weights_raw, weight_alloc, 0,
                                           in_dim, out_dim, x, n_tok) != 0);
    TEST_ASSERT(ds4_gpu_tensor_read(out, 0, out_host, out_bytes) != 0);

    float max_abs = 0.0f;
    float rms = 0.0f;
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t o = 0; o < out_dim; o++) {
            const uint8_t *row = weights + (uint64_t)o * row_bytes;
            float ref = 0.0f;
            for (uint32_t b = 0; b < in_dim / 32u; b++) {
                uint16_t scale_bits;
                memcpy(&scale_bits, row + b * 34u, sizeof(scale_bits));
                const float scale = test_f16_to_f32(scale_bits);
                const int8_t *qs = (const int8_t *)(row + b * 34u + 2u);
                for (uint32_t i = 0; i < 32; i++) {
                    ref += scale * (float)qs[i] *
                           x_host[(uint64_t)t * in_dim + b * 32u + i];
                }
            }
            const float got = out_host[(uint64_t)t * out_dim + o];
            TEST_ASSERT(isfinite(got));
            const float err = fabsf(got - ref);
            if (err > max_abs) max_abs = err;
            rms += err * err;
        }
    }
    rms = sqrtf(rms / (float)(n_tok * out_dim));
    TEST_ASSERT(max_abs < 0.08f);
    TEST_ASSERT(rms < 0.02f);

    free(x_host);
    free(out_host);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    free(weights_raw);
}

#ifdef __APPLE__
static void test_metal_q8_0_decode_batch_exact_case(
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t max_lanes,
        uint32_t modes) {
    const uint64_t weight_offset = 64;
    const uint64_t x_prefix = 11u * sizeof(float);
    const uint64_t x_suffix = 13u * sizeof(float);
    const uint64_t out_prefix = 7u * sizeof(float);
    const uint64_t out_suffix = 17u * sizeof(float);
    const float guard = -9876.5f;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u;
    const uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t weight_alloc = test_round_up_u64(
        weight_offset + weight_bytes + 64u, (uint64_t)getpagesize());
    const uint64_t x_bytes = (uint64_t)max_lanes * in_dim * sizeof(float);
    const uint64_t out_bytes = (uint64_t)max_lanes * out_dim * sizeof(float);
    const uint64_t x_alloc = x_prefix + x_bytes + x_suffix;
    const uint64_t out_alloc = out_prefix + out_bytes + out_suffix;

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;
    memset(weights_raw, 0xa5, (size_t)weight_alloc);
    test_fill_q8_0_weights((uint8_t *)weights_raw + weight_offset, in_dim, out_dim);

    ds4_gpu_tensor *x_base = ds4_gpu_tensor_alloc(x_alloc);
    ds4_gpu_tensor *batch_out_base = ds4_gpu_tensor_alloc(out_alloc);
    ds4_gpu_tensor *x = x_base ? ds4_gpu_tensor_view(x_base, x_prefix, x_bytes) : NULL;
    ds4_gpu_tensor *batch_out = batch_out_base ?
        ds4_gpu_tensor_view(batch_out_base, out_prefix, out_bytes) : NULL;
    ds4_gpu_tensor *solo_out = ds4_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    float *x_host = malloc((size_t)x_bytes);
    float *batch_host = malloc((size_t)out_bytes);
    float *solo_host = malloc((size_t)out_bytes);
    float *guard_host = malloc((size_t)(x_alloc > out_alloc ? x_alloc : out_alloc));
    TEST_ASSERT(x_base && batch_out_base && x && batch_out && solo_out &&
                x_host && batch_host && solo_host && guard_host);
    if (!x_base || !batch_out_base || !x || !batch_out || !solo_out ||
        !x_host || !batch_host || !solo_host || !guard_host) goto done;

    TEST_ASSERT(ds4_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    ds4_gpu_set_quality(false);
    TEST_ASSERT(ds4_gpu_tensor_fill_f32(x_base, guard, x_alloc / sizeof(float)) != 0);
    for (uint32_t B = 2; B <= max_lanes; B++) {
        for (uint32_t mode = 0; mode < modes; mode++) {
            for (uint32_t lane = 0; lane < B; lane++) {
                /* mode 0 shuffles distinct activation rows; mode 1 duplicates
                 * every row to make lane aliasing/cross-talk deterministic. */
                const uint32_t source = mode ? 3u : (lane * 5u + B) % max_lanes;
                for (uint32_t i = 0; i < in_dim; i++) {
                    const int v = (int)((source * 29u + i * 11u + (source ^ i) * 7u) % 89u) - 44;
                    x_host[(uint64_t)lane * in_dim + i] = (float)v / 96.0f;
                }
            }
            TEST_ASSERT(ds4_gpu_tensor_fill_f32(
                            x_base, guard, x_alloc / sizeof(float)) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(x, 0, x_host,
                                               (uint64_t)B * in_dim * sizeof(float)) != 0);
            TEST_ASSERT(ds4_gpu_tensor_fill_f32(
                            batch_out_base, guard, out_alloc / sizeof(float)) != 0);

            /* Production decode owns a command batch across many primitives.
             * Exercise that lifetime instead of only the standalone path. */
            const int began = ds4_gpu_begin_commands();
            TEST_ASSERT(began != 0);
            if (began) {
                TEST_ASSERT(ds4_gpu_matmul_q8_0_decode_batch_tensor(
                                batch_out, weights_raw, weight_alloc, weight_offset,
                                in_dim, out_dim, x, B) != 0);
                TEST_ASSERT(ds4_gpu_end_commands() != 0);
            }
            TEST_ASSERT(ds4_gpu_tensor_read(batch_out, 0, batch_host,
                                             (uint64_t)B * out_dim * sizeof(float)) != 0);

            for (uint32_t lane = 0; lane < B; lane++) {
                ds4_gpu_tensor *x_lane = ds4_gpu_tensor_view(
                    x, (uint64_t)lane * in_dim * sizeof(float),
                    (uint64_t)in_dim * sizeof(float));
                TEST_ASSERT(x_lane != NULL);
                if (!x_lane) continue;
                TEST_ASSERT(ds4_gpu_matmul_q8_0_tensor(
                                solo_out, weights_raw, weight_alloc, weight_offset,
                                in_dim, out_dim, x_lane, 1) != 0);
                TEST_ASSERT(ds4_gpu_tensor_read(
                                solo_out, 0, solo_host + (uint64_t)lane * out_dim,
                                (uint64_t)out_dim * sizeof(float)) != 0);
                ds4_gpu_tensor_free(x_lane);
            }
            if (memcmp(batch_host, solo_host,
                       (size_t)((uint64_t)B * out_dim * sizeof(float))) != 0) {
                uint64_t at = 0;
                const uint64_t n = (uint64_t)B * out_dim;
                while (at < n && memcmp(&batch_host[at], &solo_host[at], sizeof(float)) == 0) at++;
                fprintf(stderr,
                        "ds4-test: exact Q8 decode batch mismatch B=%u mode=%u elem=%llu\n",
                        B, mode, (unsigned long long)at);
                TEST_ASSERT(false);
            }

            TEST_ASSERT(ds4_gpu_tensor_read(batch_out_base, 0, guard_host, out_alloc) != 0);
            for (uint64_t i = 0; i < out_prefix / sizeof(float); i++) {
                TEST_ASSERT(memcmp(&guard_host[i], &guard, sizeof(float)) == 0);
            }
            const uint64_t out_used =
                (out_prefix + (uint64_t)B * out_dim * sizeof(float)) / sizeof(float);
            for (uint64_t i = out_used; i < out_alloc / sizeof(float); i++) {
                TEST_ASSERT(memcmp(&guard_host[i], &guard, sizeof(float)) == 0);
            }
            TEST_ASSERT(ds4_gpu_tensor_read(x_base, 0, guard_host, x_alloc) != 0);
            for (uint64_t i = 0; i < x_prefix / sizeof(float); i++) {
                TEST_ASSERT(memcmp(&guard_host[i], &guard, sizeof(float)) == 0);
            }
            const uint64_t x_after = (x_prefix + x_bytes) / sizeof(float);
            for (uint64_t i = x_after; i < x_alloc / sizeof(float); i++) {
                TEST_ASSERT(memcmp(&guard_host[i], &guard, sizeof(float)) == 0);
            }
        }
    }

done:
    free(x_host);
    free(batch_host);
    free(solo_host);
    free(guard_host);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(batch_out);
    ds4_gpu_tensor_free(solo_out);
    ds4_gpu_tensor_free(x_base);
    ds4_gpu_tensor_free(batch_out_base);
    free(weights_raw);
}

static void test_metal_q8_0_decode_batch_exact(void) {
    /* More than one full nsg=4 block-stride proves repeated accumulation and
     * keeps the odd NR0 tail plus every supported lane count covered. */
    test_metal_q8_0_decode_batch_exact_case(2048, 67, 8, 2);

    /* The vocabulary-sized route selects nsg=8.  Keep this case narrow: the
     * branch/reduction shape matters here, not another full lane sweep. */
    test_metal_q8_0_decode_batch_exact_case(32, 65537, 2, 1);
}

typedef struct {
    ds4_gpu_tensor *base;
    ds4_gpu_tensor *view;
    uint64_t prefix;
    uint64_t payload;
    uint64_t total;
} test_metal_guarded_tensor;

static test_metal_guarded_tensor test_metal_guarded_tensor_alloc(
        uint64_t payload, uint64_t prefix_floats, uint64_t suffix_floats) {
    test_metal_guarded_tensor g = {
        .prefix = prefix_floats * sizeof(float),
        .payload = payload,
        .total = (prefix_floats + suffix_floats) * sizeof(float) + payload,
    };
    g.base = ds4_gpu_tensor_alloc(g.total);
    g.view = g.base ? ds4_gpu_tensor_view(g.base, g.prefix, payload) : NULL;
    TEST_ASSERT(g.base != NULL && g.view != NULL);
    return g;
}

static void test_metal_guarded_tensor_free(test_metal_guarded_tensor *g) {
    ds4_gpu_tensor_free(g->view);
    ds4_gpu_tensor_free(g->base);
    memset(g, 0, sizeof(*g));
}

static void test_metal_guarded_tensor_check(
        const test_metal_guarded_tensor *g, uint64_t used, float guard) {
    TEST_ASSERT(used <= g->payload);
    float *host = malloc((size_t)g->total);
    TEST_ASSERT(host != NULL);
    if (!host) return;
    TEST_ASSERT(ds4_gpu_tensor_read(g->base, 0, host, g->total) != 0);
    const uint64_t prefix_n = g->prefix / sizeof(float);
    const uint64_t suffix_at = (g->prefix + used) / sizeof(float);
    const uint64_t total_n = g->total / sizeof(float);
    for (uint64_t i = 0; i < prefix_n; i++) {
        TEST_ASSERT(memcmp(&host[i], &guard, sizeof(float)) == 0);
    }
    for (uint64_t i = suffix_at; i < total_n; i++) {
        TEST_ASSERT(memcmp(&host[i], &guard, sizeof(float)) == 0);
    }
    free(host);
}

static void test_metal_tensor_memcmp(
        const char *label, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint64_t bytes, uint32_t B, uint32_t mode) {
    uint8_t *ah = malloc((size_t)bytes);
    uint8_t *bh = malloc((size_t)bytes);
    TEST_ASSERT(ah != NULL && bh != NULL);
    if (!ah || !bh) {
        free(ah);
        free(bh);
        return;
    }
    TEST_ASSERT(ds4_gpu_tensor_read(a, 0, ah, bytes) != 0);
    TEST_ASSERT(ds4_gpu_tensor_read(b, 0, bh, bytes) != 0);
    if (memcmp(ah, bh, (size_t)bytes) != 0) {
        uint64_t at = 0;
        while (at < bytes && ah[at] == bh[at]) at++;
        fprintf(stderr,
                "ds4-test: %s mismatch B=%u mode=%u byte=%llu\n",
                label, B, mode, (unsigned long long)at);
        TEST_ASSERT(false);
    }
    free(ah);
    free(bh);
}

static void test_metal_shared_gate_up_batch_exact(void) {
    enum { MAX_B = 8 };
    const uint32_t in_dim = 2048;
    const uint32_t out_dim = 67;
    const float clamps[] = {0.0f, 7.0f};
    const float guard = -27182.5f;
    const uint64_t gate_offset = 64;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u;
    const uint64_t weight_bytes = (uint64_t)out_dim * row_bytes;
    const uint64_t up_offset = gate_offset + weight_bytes + 64u;
    const uint64_t weight_alloc = test_round_up_u64(
        up_offset + weight_bytes + 64u, (uint64_t)getpagesize());
    const uint64_t x_row = (uint64_t)in_dim * sizeof(float);
    const uint64_t out_row = (uint64_t)out_dim * sizeof(float);

    void *weights = NULL;
    TEST_ASSERT(posix_memalign(&weights, (size_t)getpagesize(),
                               (size_t)weight_alloc) == 0);
    if (!weights) return;
    memset(weights, 0xa5, (size_t)weight_alloc);
    test_fill_q8_0_weights((uint8_t *)weights + gate_offset, in_dim, out_dim);
    test_fill_q8_0_weights((uint8_t *)weights + up_offset, in_dim, out_dim);
    for (uint32_t o = 0; o < out_dim; o++) {
        uint8_t *row = (uint8_t *)weights + up_offset + (uint64_t)o * row_bytes;
        for (uint32_t block = 0; block < in_dim / 32u; block++) {
            int8_t *qs = (int8_t *)(row + (uint64_t)block * 34u + 2u);
            for (uint32_t i = 0; i < 32; i += 3) {
                qs[i] = qs[i] == INT8_MIN ? INT8_MAX : (int8_t)-qs[i];
            }
        }
    }

    test_metal_guarded_tensor x =
        test_metal_guarded_tensor_alloc(MAX_B * x_row, 5, 7);
    test_metal_guarded_tensor fused_gate =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 7, 9);
    test_metal_guarded_tensor fused_up =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 9, 11);
    test_metal_guarded_tensor fused_mid =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 11, 13);
    test_metal_guarded_tensor batch_gate =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 13, 15);
    test_metal_guarded_tensor batch_up =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 15, 17);
    test_metal_guarded_tensor batch_mid =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 17, 5);
    test_metal_guarded_tensor lane_mid =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 3, 19);
    test_metal_guarded_tensor fused_batch_mid =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 19, 3);
    float *x_host = malloc((size_t)(MAX_B * x_row));
    float *projection_host = malloc((size_t)(MAX_B * out_row));
    TEST_ASSERT(x.view && fused_gate.view && fused_up.view && fused_mid.view &&
                batch_gate.view && batch_up.view && batch_mid.view &&
                lane_mid.view && fused_batch_mid.view && x_host && projection_host);
    if (!x.view || !fused_gate.view || !fused_up.view || !fused_mid.view ||
        !batch_gate.view || !batch_up.view || !batch_mid.view ||
        !lane_mid.view || !fused_batch_mid.view || !x_host ||
        !projection_host) goto done;

    TEST_ASSERT(ds4_gpu_set_model_map(weights, weight_alloc) != 0);
    ds4_gpu_set_quality(false);
    ds4_gpu_tensor *x_short = ds4_gpu_tensor_view(
        x.view, 0, 2u * x_row - sizeof(float));
    ds4_gpu_tensor *mid_short = ds4_gpu_tensor_view(
        fused_batch_mid.view, 0, 2u * out_row - sizeof(float));
    TEST_ASSERT(x_short && mid_short);
    if (x_short && mid_short) {
#define TEST_SHARED_BATCH_REJECT(mid_, in_, out_, x_, lanes_, clamp_) \
        TEST_ASSERT(ds4_gpu_shared_gate_up_swiglu_q8_0_decode_batch_tensor( \
                        (mid_), weights, weight_alloc, gate_offset, up_offset, \
                        (in_), (out_), (x_), (lanes_), (clamp_)) == 0)
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, in_dim, out_dim, x.view, 0, 7.0f);
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, in_dim, out_dim, x.view, 1, 7.0f);
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, in_dim, out_dim, x.view, 9, 7.0f);
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, in_dim - 1u, out_dim, x.view, 2, 7.0f);
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, 0, out_dim, x.view, 2, 7.0f);
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, in_dim, 0, x.view, 2, 7.0f);
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, in_dim, out_dim, x_short, 2, 7.0f);
        TEST_SHARED_BATCH_REJECT(mid_short, in_dim, out_dim, x.view, 2, 7.0f);
        TEST_SHARED_BATCH_REJECT(fused_batch_mid.view, in_dim, out_dim, x.view, 2, -1.0f);
#undef TEST_SHARED_BATCH_REJECT
    }
    ds4_gpu_tensor_free(x_short);
    ds4_gpu_tensor_free(mid_short);

    bool saw_clamp_edge = false;
    for (uint32_t clamp_case = 0;
         clamp_case < sizeof(clamps) / sizeof(clamps[0]); clamp_case++) {
      const float clamp = clamps[clamp_case];
      for (uint32_t B = 2; B <= MAX_B; B++) {
        for (uint32_t mode = 0; mode < 2; mode++) {
            const uint32_t case_mode = mode + 2u * clamp_case;
            for (uint32_t lane = 0; lane < B; lane++) {
                const uint32_t source = mode ? 4u : lane * 11u + B;
                for (uint32_t i = 0; i < in_dim; i++) {
                    const int v = (int)((source * 37u + i * 17u +
                                         (source ^ i) * 5u) % 109u) - 54;
                    x_host[(uint64_t)lane * in_dim + i] = (float)v / 64.0f;
                }
            }
            test_metal_guarded_tensor *all[] = {
                &x, &fused_gate, &fused_up, &fused_mid, &batch_gate,
                &batch_up, &batch_mid, &lane_mid, &fused_batch_mid,
            };
            for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
                TEST_ASSERT(ds4_gpu_tensor_fill_f32(
                                all[i]->base, guard,
                                all[i]->total / sizeof(float)) != 0);
            }
            TEST_ASSERT(ds4_gpu_tensor_write(x.view, 0, x_host, B * x_row) != 0);

            const int began = ds4_gpu_begin_commands();
            TEST_ASSERT(began != 0);
            if (began) {
                for (uint32_t lane = 0; lane < B; lane++) {
                    ds4_gpu_tensor *x_lane =
                        ds4_gpu_tensor_view(x.view, lane * x_row, x_row);
                    ds4_gpu_tensor *gate_lane = ds4_gpu_tensor_view(
                        fused_gate.view, lane * out_row, out_row);
                    ds4_gpu_tensor *up_lane = ds4_gpu_tensor_view(
                        fused_up.view, lane * out_row, out_row);
                    ds4_gpu_tensor *mid_lane = ds4_gpu_tensor_view(
                        fused_mid.view, lane * out_row, out_row);
                    TEST_ASSERT(x_lane && gate_lane && up_lane && mid_lane);
                    if (x_lane && gate_lane && up_lane && mid_lane) {
                        TEST_ASSERT(ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(
                                        gate_lane, up_lane, mid_lane,
                                        weights, weight_alloc,
                                        gate_offset, up_offset,
                                        in_dim, out_dim, x_lane, clamp) != 0);
                    }
                    ds4_gpu_tensor_free(x_lane);
                    ds4_gpu_tensor_free(gate_lane);
                    ds4_gpu_tensor_free(up_lane);
                    ds4_gpu_tensor_free(mid_lane);
                }
                TEST_ASSERT(ds4_gpu_shared_gate_up_swiglu_q8_0_decode_batch_tensor(
                                fused_batch_mid.view,
                                weights, weight_alloc,
                                gate_offset, up_offset,
                                in_dim, out_dim, x.view, B, clamp) != 0);
                TEST_ASSERT(ds4_gpu_matmul_q8_0_decode_batch_tensor(
                                batch_gate.view, weights, weight_alloc,
                                gate_offset, in_dim, out_dim, x.view, B) != 0);
                TEST_ASSERT(ds4_gpu_matmul_q8_0_decode_batch_tensor(
                                batch_up.view, weights, weight_alloc,
                                up_offset, in_dim, out_dim, x.view, B) != 0);
                TEST_ASSERT(ds4_gpu_swiglu_tensor(
                                batch_mid.view, batch_gate.view, batch_up.view,
                                B * out_dim, clamp, 1.0f) != 0);
                for (uint32_t lane = 0; lane < B; lane++) {
                    ds4_gpu_tensor *gate_lane = ds4_gpu_tensor_view(
                        batch_gate.view, lane * out_row, out_row);
                    ds4_gpu_tensor *up_lane = ds4_gpu_tensor_view(
                        batch_up.view, lane * out_row, out_row);
                    ds4_gpu_tensor *mid_lane = ds4_gpu_tensor_view(
                        lane_mid.view, lane * out_row, out_row);
                    TEST_ASSERT(gate_lane && up_lane && mid_lane);
                    if (gate_lane && up_lane && mid_lane) {
                        TEST_ASSERT(ds4_gpu_swiglu_tensor(
                                        mid_lane, gate_lane, up_lane,
                                        out_dim, clamp, 1.0f) != 0);
                    }
                    ds4_gpu_tensor_free(gate_lane);
                    ds4_gpu_tensor_free(up_lane);
                    ds4_gpu_tensor_free(mid_lane);
                }
                TEST_ASSERT(ds4_gpu_end_commands() != 0);
            }

            test_metal_tensor_memcmp("shared gate", fused_gate.view,
                                     batch_gate.view, B * out_row, B, case_mode);
            test_metal_tensor_memcmp("shared up", fused_up.view,
                                     batch_up.view, B * out_row, B, case_mode);
            test_metal_tensor_memcmp("shared fused batch", fused_batch_mid.view,
                                     fused_mid.view, B * out_row, B, case_mode);
            test_metal_tensor_memcmp("shared SwiGLU batched", fused_mid.view,
                                     batch_mid.view, B * out_row, B, case_mode);
            test_metal_tensor_memcmp("shared SwiGLU lane", fused_mid.view,
                                     lane_mid.view, B * out_row, B, case_mode);
            if (clamp == 7.0f) {
                TEST_ASSERT(ds4_gpu_tensor_read(
                                batch_gate.view, 0, projection_host,
                                B * out_row) != 0);
                for (uint32_t i = 0; i < B * out_dim; i++) {
                    if (projection_host[i] > clamp) saw_clamp_edge = true;
                }
                TEST_ASSERT(ds4_gpu_tensor_read(
                                batch_up.view, 0, projection_host,
                                B * out_row) != 0);
                for (uint32_t i = 0; i < B * out_dim; i++) {
                    if (projection_host[i] < -clamp ||
                        projection_host[i] > clamp) saw_clamp_edge = true;
                }
            }
            for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
                test_metal_guarded_tensor_check(
                    all[i], all[i] == &x ? B * x_row : B * out_row, guard);
            }
        }
      }
    }
    TEST_ASSERT(saw_clamp_edge);

    for (uint64_t i = 0; i < gate_offset; i++)
        TEST_ASSERT(((uint8_t *)weights)[i] == 0xa5);
    for (uint64_t i = gate_offset + weight_bytes; i < up_offset; i++)
        TEST_ASSERT(((uint8_t *)weights)[i] == 0xa5);
    for (uint64_t i = up_offset + weight_bytes; i < weight_alloc; i++)
        TEST_ASSERT(((uint8_t *)weights)[i] == 0xa5);

done:
    free(x_host);
    free(projection_host);
    test_metal_guarded_tensor_free(&x);
    test_metal_guarded_tensor_free(&fused_gate);
    test_metal_guarded_tensor_free(&fused_up);
    test_metal_guarded_tensor_free(&fused_mid);
    test_metal_guarded_tensor_free(&batch_gate);
    test_metal_guarded_tensor_free(&batch_up);
    test_metal_guarded_tensor_free(&batch_mid);
    test_metal_guarded_tensor_free(&lane_mid);
    test_metal_guarded_tensor_free(&fused_batch_mid);
    free(weights);
}

static void test_metal_shared_down_batch_hc_exact(void) {
    enum { MAX_B = 8, N_HC = 4 };
    const uint32_t in_dim = 2048;
    const uint32_t n_embd = 67;
    const float guard = -16180.25f;
    const uint64_t weight_offset = 96;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u;
    const uint64_t weight_bytes = (uint64_t)n_embd * row_bytes;
    const uint64_t weight_alloc = test_round_up_u64(
        weight_offset + weight_bytes + 96u, (uint64_t)getpagesize());
    const uint64_t mid_row = (uint64_t)in_dim * sizeof(float);
    const uint64_t out_row = (uint64_t)n_embd * sizeof(float);
    const uint64_t hc_row = (uint64_t)N_HC * n_embd * sizeof(float);
    const uint64_t split_row =
        (uint64_t)(2 * N_HC + N_HC * N_HC) * sizeof(float);

    void *weights = NULL;
    TEST_ASSERT(posix_memalign(&weights, (size_t)getpagesize(),
                               (size_t)weight_alloc) == 0);
    if (!weights) return;
    memset(weights, 0xa5, (size_t)weight_alloc);
    test_fill_q8_0_weights((uint8_t *)weights + weight_offset, in_dim, n_embd);

    test_metal_guarded_tensor mid =
        test_metal_guarded_tensor_alloc(MAX_B * mid_row, 5, 7);
    test_metal_guarded_tensor routed =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 7, 9);
    test_metal_guarded_tensor residual =
        test_metal_guarded_tensor_alloc(MAX_B * hc_row, 9, 11);
    test_metal_guarded_tensor split =
        test_metal_guarded_tensor_alloc(MAX_B * split_row, 11, 13);
    test_metal_guarded_tensor fused_shared =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 13, 15);
    test_metal_guarded_tensor batch_shared =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 15, 17);
    test_metal_guarded_tensor fused_hc =
        test_metal_guarded_tensor_alloc(MAX_B * hc_row, 17, 5);
    test_metal_guarded_tensor batch_hc =
        test_metal_guarded_tensor_alloc(MAX_B * hc_row, 3, 19);
    test_metal_guarded_tensor lane_hc =
        test_metal_guarded_tensor_alloc(MAX_B * hc_row, 19, 3);
    float *mid_host = malloc((size_t)(MAX_B * mid_row));
    float *routed_host = malloc((size_t)(MAX_B * out_row));
    float *residual_host = malloc((size_t)(MAX_B * hc_row));
    float *split_host = malloc((size_t)(MAX_B * split_row));
    TEST_ASSERT(mid.view && routed.view && residual.view && split.view &&
                fused_shared.view && batch_shared.view && fused_hc.view &&
                batch_hc.view && lane_hc.view && mid_host && routed_host &&
                residual_host && split_host);
    if (!mid.view || !routed.view || !residual.view || !split.view ||
        !fused_shared.view || !batch_shared.view || !fused_hc.view ||
        !batch_hc.view || !lane_hc.view || !mid_host || !routed_host ||
        !residual_host || !split_host) goto done;

    TEST_ASSERT(ds4_gpu_set_model_map(weights, weight_alloc) != 0);
    ds4_gpu_set_quality(false);
    for (uint32_t B = 2; B <= MAX_B; B++) {
        for (uint32_t mode = 0; mode < 2; mode++) {
            for (uint32_t lane = 0; lane < B; lane++) {
                const uint32_t source = mode ? 6u : lane * 13u + B;
                for (uint32_t i = 0; i < in_dim; i++) {
                    const int v = (int)((source * 41u + i * 19u +
                                         (source ^ i) * 7u) % 113u) - 56;
                    mid_host[(uint64_t)lane * in_dim + i] = (float)v / 128.0f;
                }
                for (uint32_t d = 0; d < n_embd; d++) {
                    const int v = (int)((source * 23u + d * 11u) % 79u) - 39;
                    routed_host[(uint64_t)lane * n_embd + d] = (float)v / 88.0f;
                }
                for (uint32_t hc = 0; hc < N_HC; hc++) {
                    for (uint32_t d = 0; d < n_embd; d++) {
                        const int v = (int)((source * 29u + hc * 17u + d * 3u) % 83u) - 41;
                        residual_host[((uint64_t)lane * N_HC + hc) * n_embd + d] =
                            (float)v / 92.0f;
                    }
                }
                float *lane_split = split_host +
                    (uint64_t)lane * (2 * N_HC + N_HC * N_HC);
                for (uint32_t hc = 0; hc < N_HC; hc++) {
                    lane_split[hc] = (float)(hc + 1u) / 9.0f;
                    lane_split[N_HC + hc] =
                        (float)((int)((source + hc * 3u) % 17u) - 8) / 14.0f;
                    for (uint32_t src = 0; src < N_HC; src++) {
                        const int v = (int)((source * 7u + hc * 5u + src * 3u) % 29u) - 14;
                        lane_split[2 * N_HC + hc * N_HC + src] =
                            (float)v / 24.0f;
                    }
                }
            }

            test_metal_guarded_tensor *all[] = {
                &mid, &routed, &residual, &split, &fused_shared,
                &batch_shared, &fused_hc, &batch_hc, &lane_hc,
            };
            for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
                TEST_ASSERT(ds4_gpu_tensor_fill_f32(
                                all[i]->base, guard,
                                all[i]->total / sizeof(float)) != 0);
            }
            TEST_ASSERT(ds4_gpu_tensor_write(mid.view, 0, mid_host, B * mid_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(
                            routed.view, 0, routed_host, B * out_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(
                            residual.view, 0, residual_host, B * hc_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(
                            split.view, 0, split_host, B * split_row) != 0);

            ds4_gpu_tensor *batch_hc_used =
                ds4_gpu_tensor_view(batch_hc.view, 0, B * hc_row);
            TEST_ASSERT(batch_hc_used != NULL);
            const int began = ds4_gpu_begin_commands();
            TEST_ASSERT(began != 0);
            if (began && batch_hc_used) {
                for (uint32_t lane = 0; lane < B; lane++) {
                    ds4_gpu_tensor *mid_lane = ds4_gpu_tensor_view(
                        mid.view, lane * mid_row, mid_row);
                    ds4_gpu_tensor *routed_lane = ds4_gpu_tensor_view(
                        routed.view, lane * out_row, out_row);
                    ds4_gpu_tensor *res_lane = ds4_gpu_tensor_view(
                        residual.view, lane * hc_row, hc_row);
                    ds4_gpu_tensor *split_lane = ds4_gpu_tensor_view(
                        split.view, lane * split_row, split_row);
                    ds4_gpu_tensor *shared_lane = ds4_gpu_tensor_view(
                        fused_shared.view, lane * out_row, out_row);
                    ds4_gpu_tensor *hc_lane = ds4_gpu_tensor_view(
                        fused_hc.view, lane * hc_row, hc_row);
                    TEST_ASSERT(mid_lane && routed_lane && res_lane &&
                                split_lane && shared_lane && hc_lane);
                    if (mid_lane && routed_lane && res_lane && split_lane &&
                        shared_lane && hc_lane) {
                        TEST_ASSERT(ds4_gpu_shared_down_hc_expand_q8_0_tensor(
                                        hc_lane, shared_lane,
                                        weights, weight_alloc, weight_offset,
                                        in_dim, n_embd, mid_lane, routed_lane,
                                        res_lane, split_lane,
                                        n_embd, N_HC) != 0);
                    }
                    ds4_gpu_tensor_free(mid_lane);
                    ds4_gpu_tensor_free(routed_lane);
                    ds4_gpu_tensor_free(res_lane);
                    ds4_gpu_tensor_free(split_lane);
                    ds4_gpu_tensor_free(shared_lane);
                    ds4_gpu_tensor_free(hc_lane);
                }
                TEST_ASSERT(ds4_gpu_matmul_q8_0_decode_batch_tensor(
                                batch_shared.view, weights, weight_alloc,
                                weight_offset, in_dim, n_embd, mid.view, B) != 0);
                TEST_ASSERT(ds4_gpu_hc_expand_add_split_tensor(
                                batch_hc_used, routed.view, batch_shared.view,
                                residual.view, split.view, n_embd, N_HC) != 0);
                for (uint32_t lane = 0; lane < B; lane++) {
                    ds4_gpu_tensor *shared_lane = ds4_gpu_tensor_view(
                        batch_shared.view, lane * out_row, out_row);
                    ds4_gpu_tensor *routed_lane = ds4_gpu_tensor_view(
                        routed.view, lane * out_row, out_row);
                    ds4_gpu_tensor *res_lane = ds4_gpu_tensor_view(
                        residual.view, lane * hc_row, hc_row);
                    ds4_gpu_tensor *split_lane = ds4_gpu_tensor_view(
                        split.view, lane * split_row, split_row);
                    ds4_gpu_tensor *hc_lane = ds4_gpu_tensor_view(
                        lane_hc.view, lane * hc_row, hc_row);
                    TEST_ASSERT(shared_lane && routed_lane && res_lane &&
                                split_lane && hc_lane);
                    if (shared_lane && routed_lane && res_lane &&
                        split_lane && hc_lane) {
                        TEST_ASSERT(ds4_gpu_hc_expand_add_split_tensor(
                                        hc_lane, routed_lane, shared_lane,
                                        res_lane, split_lane,
                                        n_embd, N_HC) != 0);
                    }
                    ds4_gpu_tensor_free(shared_lane);
                    ds4_gpu_tensor_free(routed_lane);
                    ds4_gpu_tensor_free(res_lane);
                    ds4_gpu_tensor_free(split_lane);
                    ds4_gpu_tensor_free(hc_lane);
                }
                TEST_ASSERT(ds4_gpu_end_commands() != 0);
            }
            ds4_gpu_tensor_free(batch_hc_used);

            test_metal_tensor_memcmp("shared down", fused_shared.view,
                                     batch_shared.view, B * out_row, B, mode);
            test_metal_tensor_memcmp("shared down HC batched", fused_hc.view,
                                     batch_hc.view, B * hc_row, B, mode);
            test_metal_tensor_memcmp("shared down HC lane", fused_hc.view,
                                     lane_hc.view, B * hc_row, B, mode);
            test_metal_guarded_tensor_check(&mid, B * mid_row, guard);
            test_metal_guarded_tensor_check(&routed, B * out_row, guard);
            test_metal_guarded_tensor_check(&residual, B * hc_row, guard);
            test_metal_guarded_tensor_check(&split, B * split_row, guard);
            test_metal_guarded_tensor_check(&fused_shared, B * out_row, guard);
            test_metal_guarded_tensor_check(&batch_shared, B * out_row, guard);
            test_metal_guarded_tensor_check(&fused_hc, B * hc_row, guard);
            test_metal_guarded_tensor_check(&batch_hc, B * hc_row, guard);
            test_metal_guarded_tensor_check(&lane_hc, B * hc_row, guard);
        }
    }

    for (uint64_t i = 0; i < weight_offset; i++)
        TEST_ASSERT(((uint8_t *)weights)[i] == 0xa5);
    for (uint64_t i = weight_offset + weight_bytes; i < weight_alloc; i++)
        TEST_ASSERT(((uint8_t *)weights)[i] == 0xa5);

done:
    free(mid_host);
    free(routed_host);
    free(residual_host);
    free(split_host);
    test_metal_guarded_tensor_free(&mid);
    test_metal_guarded_tensor_free(&routed);
    test_metal_guarded_tensor_free(&residual);
    test_metal_guarded_tensor_free(&split);
    test_metal_guarded_tensor_free(&fused_shared);
    test_metal_guarded_tensor_free(&batch_shared);
    test_metal_guarded_tensor_free(&fused_hc);
    test_metal_guarded_tensor_free(&batch_hc);
    test_metal_guarded_tensor_free(&lane_hc);
    free(weights);
}

static void test_metal_attn_output_b_batch_hc_exact(void) {
    enum { MAX_B = 8, N_HC = 4 };
    const uint32_t in_dim = 2048;
    const uint32_t n_embd = 67; /* exercises the output tail */
    const uint64_t weight_offset = 64;
    const float guard = -31415.75f;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u;
    const uint64_t weight_bytes = (uint64_t)n_embd * row_bytes;
    const uint64_t weight_alloc = test_round_up_u64(
        weight_offset + weight_bytes + 64u, (uint64_t)getpagesize());
    const uint64_t x_row = (uint64_t)in_dim * sizeof(float);
    const uint64_t out_row = (uint64_t)n_embd * sizeof(float);
    const uint64_t hc_row = (uint64_t)N_HC * n_embd * sizeof(float);
    const uint64_t post_row = (uint64_t)N_HC * sizeof(float);
    const uint64_t comb_row = (uint64_t)N_HC * N_HC * sizeof(float);
    const uint64_t split_row = (uint64_t)(2 * N_HC + N_HC * N_HC) * sizeof(float);

    void *weights = NULL;
    TEST_ASSERT(posix_memalign(&weights, (size_t)getpagesize(),
                               (size_t)weight_alloc) == 0);
    if (!weights) return;
    memset(weights, 0xa5, (size_t)weight_alloc);
    test_fill_q8_0_weights((uint8_t *)weights + weight_offset, in_dim, n_embd);

    test_metal_guarded_tensor x =
        test_metal_guarded_tensor_alloc(MAX_B * x_row, 5, 7);
    test_metal_guarded_tensor residual =
        test_metal_guarded_tensor_alloc(MAX_B * hc_row, 9, 11);
    test_metal_guarded_tensor post =
        test_metal_guarded_tensor_alloc(MAX_B * post_row, 3, 13);
    test_metal_guarded_tensor comb =
        test_metal_guarded_tensor_alloc(MAX_B * comb_row, 15, 5);
    test_metal_guarded_tensor split =
        test_metal_guarded_tensor_alloc(MAX_B * split_row, 7, 9);
    test_metal_guarded_tensor batch_attn =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 11, 15);
    test_metal_guarded_tensor batch_hc =
        test_metal_guarded_tensor_alloc(MAX_B * hc_row, 13, 3);
    test_metal_guarded_tensor fused_attn =
        test_metal_guarded_tensor_alloc(MAX_B * out_row, 17, 7);
    test_metal_guarded_tensor fused_hc =
        test_metal_guarded_tensor_alloc(MAX_B * hc_row, 5, 17);
    if (!x.view || !residual.view || !post.view || !comb.view || !split.view ||
        !batch_attn.view || !batch_hc.view || !fused_attn.view || !fused_hc.view) {
        goto done;
    }

    float *x_host = malloc((size_t)(MAX_B * x_row));
    float *residual_host = malloc((size_t)(MAX_B * hc_row));
    float *post_host = malloc((size_t)(MAX_B * post_row));
    float *comb_host = malloc((size_t)(MAX_B * comb_row));
    float *split_host = malloc((size_t)(MAX_B * split_row));
    float *batch_attn_host = malloc((size_t)(MAX_B * out_row));
    float *fused_attn_host = malloc((size_t)(MAX_B * out_row));
    float *batch_hc_host = malloc((size_t)(MAX_B * hc_row));
    float *fused_hc_host = malloc((size_t)(MAX_B * hc_row));
    TEST_ASSERT(x_host && residual_host && post_host && comb_host && split_host &&
                batch_attn_host && fused_attn_host && batch_hc_host && fused_hc_host);
    if (!x_host || !residual_host || !post_host || !comb_host || !split_host ||
        !batch_attn_host || !fused_attn_host || !batch_hc_host || !fused_hc_host) {
        free(x_host); free(residual_host); free(post_host); free(comb_host);
        free(split_host); free(batch_attn_host); free(fused_attn_host);
        free(batch_hc_host); free(fused_hc_host);
        goto done;
    }

    TEST_ASSERT(ds4_gpu_set_model_map(weights, weight_alloc) != 0);
    ds4_gpu_set_quality(false);
    for (uint32_t B = 2; B <= MAX_B; B++) {
        for (uint32_t mode = 0; mode < 2; mode++) {
            for (uint32_t lane = 0; lane < B; lane++) {
                const uint32_t source = mode ? 3u : lane * 7u + B;
                for (uint32_t i = 0; i < in_dim; i++) {
                    const int v = (int)((source * 31u + i * 13u +
                                         (source ^ i) * 3u) % 101u) - 50;
                    x_host[(uint64_t)lane * in_dim + i] = (float)v / 112.0f;
                }
                for (uint32_t hc = 0; hc < N_HC; hc++) {
                    post_host[(uint64_t)lane * N_HC + hc] =
                        (float)((int)((source + 2u) * (hc + 3u) % 19u) - 9) / 16.0f;
                    for (uint32_t d = 0; d < n_embd; d++) {
                        const int v = (int)((source * 17u + hc * 11u + d * 5u) % 73u) - 36;
                        residual_host[((uint64_t)lane * N_HC + hc) * n_embd + d] =
                            (float)v / 80.0f;
                    }
                    for (uint32_t src = 0; src < N_HC; src++) {
                        const int v = (int)((source * 5u + hc * 7u + src * 3u) % 23u) - 11;
                        comb_host[((uint64_t)lane * N_HC + hc) * N_HC + src] =
                            (float)v / 20.0f;
                    }
                }
                float *lane_split = split_host +
                    (uint64_t)lane * (2 * N_HC + N_HC * N_HC);
                for (uint32_t hc = 0; hc < N_HC; hc++) {
                    lane_split[hc] = (float)(hc + 1u) / 8.0f; /* pre: unused here */
                    lane_split[N_HC + hc] =
                        post_host[(uint64_t)lane * N_HC + hc];
                }
                memcpy(lane_split + 2 * N_HC,
                       comb_host + (uint64_t)lane * N_HC * N_HC,
                       (size_t)comb_row);
            }

            test_metal_guarded_tensor *all[] = {
                &x, &residual, &post, &comb, &split, &batch_attn,
                &batch_hc, &fused_attn, &fused_hc,
            };
            for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
                TEST_ASSERT(ds4_gpu_tensor_fill_f32(
                                all[i]->base, guard,
                                all[i]->total / sizeof(float)) != 0);
            }
            TEST_ASSERT(ds4_gpu_tensor_write(x.view, 0, x_host, B * x_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(residual.view, 0, residual_host,
                                               B * hc_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(post.view, 0, post_host, B * post_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(comb.view, 0, comb_host, B * comb_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_write(split.view, 0, split_host, B * split_row) != 0);

            ds4_gpu_tensor *batch_hc_used =
                ds4_gpu_tensor_view(batch_hc.view, 0, B * hc_row);
            TEST_ASSERT(batch_hc_used != NULL);
            const int began = ds4_gpu_begin_commands();
            TEST_ASSERT(began != 0);
            if (began && batch_hc_used) {
                for (uint32_t lane = 0; lane < B; lane++) {
                    ds4_gpu_tensor *x_lane = ds4_gpu_tensor_view(x.view, lane * x_row, x_row);
                    ds4_gpu_tensor *res_lane = ds4_gpu_tensor_view(
                        residual.view, lane * hc_row, hc_row);
                    ds4_gpu_tensor *split_lane = ds4_gpu_tensor_view(
                        split.view, lane * split_row, split_row);
                    ds4_gpu_tensor *attn_lane = ds4_gpu_tensor_view(
                        fused_attn.view, lane * out_row, out_row);
                    ds4_gpu_tensor *hc_lane = ds4_gpu_tensor_view(
                        fused_hc.view, lane * hc_row, hc_row);
                    TEST_ASSERT(x_lane && res_lane && split_lane && attn_lane && hc_lane);
                    if (x_lane && res_lane && split_lane && attn_lane && hc_lane) {
                        TEST_ASSERT(ds4_gpu_matmul_q8_0_hc_expand_tensor(
                                        hc_lane, attn_lane, weights, weight_alloc,
                                        weight_offset, in_dim, n_embd, x_lane,
                                        res_lane, split_lane, n_embd, N_HC) != 0);
                    }
                    ds4_gpu_tensor_free(x_lane);
                    ds4_gpu_tensor_free(res_lane);
                    ds4_gpu_tensor_free(split_lane);
                    ds4_gpu_tensor_free(attn_lane);
                    ds4_gpu_tensor_free(hc_lane);
                }
                TEST_ASSERT(ds4_gpu_matmul_q8_0_decode_batch_tensor(
                                batch_attn.view, weights, weight_alloc,
                                weight_offset, in_dim, n_embd, x.view, B) != 0);
                TEST_ASSERT(ds4_gpu_hc_expand_tensor(
                                batch_hc_used, batch_attn.view, residual.view,
                                post.view, comb.view, n_embd, N_HC) != 0);
                TEST_ASSERT(ds4_gpu_end_commands() != 0);
            }
            ds4_gpu_tensor_free(batch_hc_used);

            TEST_ASSERT(ds4_gpu_tensor_read(batch_attn.view, 0, batch_attn_host,
                                              B * out_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_read(fused_attn.view, 0, fused_attn_host,
                                              B * out_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_read(batch_hc.view, 0, batch_hc_host,
                                              B * hc_row) != 0);
            TEST_ASSERT(ds4_gpu_tensor_read(fused_hc.view, 0, fused_hc_host,
                                              B * hc_row) != 0);
            if (memcmp(batch_attn_host, fused_attn_host, (size_t)(B * out_row)) != 0) {
                fprintf(stderr, "ds4-test: attn output_b mismatch B=%u mode=%u\n", B, mode);
                TEST_ASSERT(false);
            }
            if (memcmp(batch_hc_host, fused_hc_host, (size_t)(B * hc_row)) != 0) {
                fprintf(stderr, "ds4-test: after_attn_hc mismatch B=%u mode=%u\n", B, mode);
                TEST_ASSERT(false);
            }

            test_metal_guarded_tensor_check(&x, B * x_row, guard);
            test_metal_guarded_tensor_check(&residual, B * hc_row, guard);
            test_metal_guarded_tensor_check(&post, B * post_row, guard);
            test_metal_guarded_tensor_check(&comb, B * comb_row, guard);
            test_metal_guarded_tensor_check(&split, B * split_row, guard);
            test_metal_guarded_tensor_check(&batch_attn, B * out_row, guard);
            test_metal_guarded_tensor_check(&batch_hc, B * hc_row, guard);
            test_metal_guarded_tensor_check(&fused_attn, B * out_row, guard);
            test_metal_guarded_tensor_check(&fused_hc, B * hc_row, guard);
        }
    }

    free(x_host); free(residual_host); free(post_host); free(comb_host);
    free(split_host); free(batch_attn_host); free(fused_attn_host);
    free(batch_hc_host); free(fused_hc_host);

    for (uint64_t i = 0; i < weight_offset; i++) {
        TEST_ASSERT(((uint8_t *)weights)[i] == 0xa5);
    }
    for (uint64_t i = weight_offset + weight_bytes; i < weight_alloc; i++) {
        TEST_ASSERT(((uint8_t *)weights)[i] == 0xa5);
    }

done:
    test_metal_guarded_tensor_free(&x);
    test_metal_guarded_tensor_free(&residual);
    test_metal_guarded_tensor_free(&post);
    test_metal_guarded_tensor_free(&comb);
    test_metal_guarded_tensor_free(&split);
    test_metal_guarded_tensor_free(&batch_attn);
    test_metal_guarded_tensor_free(&batch_hc);
    test_metal_guarded_tensor_free(&fused_attn);
    test_metal_guarded_tensor_free(&fused_hc);
    free(weights);
}
#endif

static void test_metal_kernel_group(void) {
    test_metal_f16_matvec_fast_nr0_4();
    test_metal_f16_prefill_matmul();
    test_metal_q8_0_prefill_matmul();
#ifdef __APPLE__
    test_metal_q8_0_decode_batch_exact();
    test_metal_shared_gate_up_batch_exact();
    test_metal_shared_down_batch_hc_exact();
    test_metal_attn_output_b_batch_hc_exact();
#endif
}

static void test_metal_short_prefill_ratio4(void) {
    ds4_engine *engine = test_get_engine(false);
    if (!engine) return;

    const int tokens[] = {
        ds4_token_user(engine),
        ds4_token_assistant(engine),
        ds4_token_eos(engine),
    };
    for (size_t i = 0; i < sizeof(tokens) / sizeof(tokens[0]); i++) {
        TEST_ASSERT(tokens[i] >= 0);
        if (tokens[i] < 0) return;
    }

    for (size_t n = 1; n <= 3; n++) {
        ds4_tokens prompt = {0};
        for (size_t i = 0; i < n; i++) {
            ds4_tokens_push(&prompt, tokens[i]);
        }
        TEST_ASSERT(prompt.len == (int)n);

        ds4_session *session = NULL;
        TEST_ASSERT(ds4_session_create(&session, engine, 2048) == 0);
        if (!session) {
            ds4_tokens_free(&prompt);
            return;
        }

        char err[160] = {0};
        const int rc = ds4_session_sync(session, &prompt, err, sizeof(err));
        if (rc != 0) {
            fprintf(stderr, "ds4-test: short prefill failed for %zu token(s): %s\n",
                    n, err);
        }
        TEST_ASSERT(rc == 0);

        ds4_session_free(session);
        ds4_tokens_free(&prompt);
    }
}

static char *test_read_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long len = ftell(fp);
    if (len < 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    char *s = malloc((size_t)len + 1);
    if (!s) {
        fclose(fp);
        return NULL;
    }
    size_t nread = fread(s, 1, (size_t)len, fp);
    fclose(fp);
    if (nread != (size_t)len) {
        free(s);
        return NULL;
    }
    s[len] = '\0';
    return s;
}

typedef struct {
    const char *name;
    int number;
} test_long_fact;

static const test_long_fact test_long_facts[] = {
    {"Bob", 34},
    {"Alice", 52},
    {"Clara", 71},
    {"Diego", 93},
    {"Elena", 16},
    {"Felix", 88},
    {"Greta", 47},
    {"Hugo", 29},
    {"Iris", 64},
    {"Jonas", 12},
    {"Kira", 81},
    {"Leo", 39},
    {"Marta", 76},
    {"Nadia", 23},
    {"Owen", 58},
    {"Priya", 97},
};

static bool test_is_name_boundary(char c) {
    unsigned char uc = (unsigned char)c;
    return c == '\0' || !(isalnum(uc) || c == '_');
}

static bool test_parse_assignment_value(const char *p, int *value) {
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '=') return false;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (!isdigit((unsigned char)*p)) return false;

    int v = 0;
    while (isdigit((unsigned char)*p)) {
        v = v * 10 + (*p - '0');
        p++;
    }
    *value = v;
    return true;
}

static bool test_output_has_fact(const char *text, const test_long_fact *fact) {
    const size_t name_len = strlen(fact->name);
    const char *p = text;
    bool saw_wrong_assignment = false;
    int wrong_value = -1;

    while ((p = strstr(p, fact->name)) != NULL) {
        const bool before_ok = p == text || test_is_name_boundary(p[-1]);
        const bool after_ok = test_is_name_boundary(p[name_len]) ||
                              p[name_len] == ' ' ||
                              p[name_len] == '\t' ||
                              p[name_len] == '=';
        if (before_ok && after_ok) {
            int value = 0;
            if (test_parse_assignment_value(p + name_len, &value)) {
                if (value == fact->number) return true;
                saw_wrong_assignment = true;
                wrong_value = value;
            }
        }
        p += name_len;
    }

    if (saw_wrong_assignment) {
        fprintf(stderr,
                "ds4-test: long-context wrong assignment for %s: got %d expected %d\n",
                fact->name, wrong_value, fact->number);
    } else {
        fprintf(stderr,
                "ds4-test: long-context missing assignment for %s=%d\n",
                fact->name, fact->number);
    }
    return false;
}

static int test_hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
    return -1;
}

static bool test_hex_to_bytes(const char *hex, unsigned char *out, int cap, int *len) {
    int n = 0;
    while (*hex && !isspace((unsigned char)*hex)) {
        int hi = test_hex_digit(hex[0]);
        int lo = test_hex_digit(hex[1]);
        if (hi < 0 || lo < 0 || n >= cap) return false;
        out[n++] = (unsigned char)((hi << 4) | lo);
        hex += 2;
    }
    *len = n;
    return true;
}

static bool test_token_bytes_equal(ds4_engine *engine, int token,
                                   const unsigned char *want, int want_len) {
    size_t got_len = 0;
    char *got = ds4_token_text(engine, token, &got_len);
    bool eq = got && got_len == (size_t)want_len &&
              memcmp(got, want, (size_t)want_len) == 0;
    free(got);
    return eq;
}

static void test_long_prefill_progress(void *ud, const char *event, int current, int total) {
    (void)ud;
    if (strcmp(event, "prefill_chunk")) return;
    if (current == 0 || current == total || current % 8192 == 0) {
        fprintf(stderr, "ds4-test: long-context prefill %d/%d\n", current, total);
    }
}

static void test_long_story_fact_recall(void) {
    const char *prompt_path = getenv("DS4_TEST_LONG_PROMPT");
    if (!prompt_path || !prompt_path[0]) {
        prompt_path = "tests/long_context_story_prompt.txt";
    }
    char *prompt_text = test_read_file(prompt_path);
    TEST_ASSERT(prompt_text != NULL);
    if (!prompt_text) return;

    ds4_engine *engine = test_get_engine(false);
    if (!engine) {
        free(prompt_text);
        return;
    }

    ds4_tokens prompt = {0};
    ds4_tokenize_rendered_chat(engine, prompt_text, &prompt);
    TEST_ASSERT(prompt.len > 30000);

    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, 100000) == 0);
    if (!session) {
        ds4_tokens_free(&prompt);
        free(prompt_text);
        return;
    }

    char err[160];
    ds4_session_set_progress(session, test_long_prefill_progress, NULL);
    TEST_ASSERT(ds4_session_sync(session, &prompt, err, sizeof(err)) == 0);
    ds4_session_set_progress(session, NULL, NULL);

    buf out = {0};
    uint64_t rng = 12345;
    int generated = 0;
    bool decode_ok = true;
    for (; generated < 350; generated++) {
        int token = ds4_session_sample(session, 0.0f, 0, 1.0f, 0.0f, &rng);
        if (token == ds4_token_eos(engine)) break;

        size_t piece_len = 0;
        char *piece = ds4_token_text(engine, token, &piece_len);
        buf_append(&out, piece, piece_len);
        free(piece);

        if (ds4_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
    }

    const char *text = out.ptr ? out.ptr : "";
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(generated > 0);
    for (size_t i = 0; i < sizeof(test_long_facts) / sizeof(test_long_facts[0]); i++) {
        TEST_ASSERT(test_output_has_fact(text, &test_long_facts[i]));
    }

    buf_free(&out);
    ds4_session_free(session);
    ds4_tokens_free(&prompt);
    free(prompt_text);
}

#define TEST_VEC_MAX_STEPS 16
#define TEST_VEC_MAX_TOP 32
#define TEST_VEC_MAX_TOKEN_BYTES 128

typedef struct {
    unsigned char bytes[TEST_VEC_MAX_TOKEN_BYTES];
    int len;
    float logprob;
} test_vec_top;

typedef struct {
    unsigned char selected[TEST_VEC_MAX_TOKEN_BYTES];
    int selected_len;
    int ntop;
    test_vec_top top[TEST_VEC_MAX_TOP];
} test_vec_step;

typedef struct {
    char id[96];
    char prompt_path[512];
    int ctx;
    int nsteps;
    test_vec_step steps[TEST_VEC_MAX_STEPS];
} test_vec_case;

static char *test_trim_line(char *line) {
    while (*line && isspace((unsigned char)*line)) line++;
    size_t n = strlen(line);
    while (n && isspace((unsigned char)line[n - 1])) line[--n] = '\0';
    return line;
}

static bool test_read_vector_case(FILE *fp, test_vec_case *vc) {
    char line[2048];
    memset(vc, 0, sizeof(*vc));
    while (fgets(line, sizeof(line), fp)) {
        char *p = test_trim_line(line);
        if (!p[0] || p[0] == '#') continue;
        if (sscanf(p, "case %95s %d %d %511s",
                   vc->id, &vc->ctx, &vc->nsteps, vc->prompt_path) == 4) {
            TEST_ASSERT(vc->nsteps > 0 && vc->nsteps <= TEST_VEC_MAX_STEPS);
            return true;
        }
        TEST_ASSERT(!"unexpected line before vector case");
    }
    return false;
}

static bool test_fill_vector_case(FILE *fp, test_vec_case *vc) {
    char line[2048];
    int step_index = -1;
    int top_index = 0;

    while (fgets(line, sizeof(line), fp)) {
        char *p = test_trim_line(line);
        if (!p[0] || p[0] == '#') continue;
        if (!strcmp(p, "end")) return true;

        if (!strncmp(p, "step ", 5)) {
            char hex[TEST_VEC_MAX_TOKEN_BYTES * 2 + 2];
            int ntop = 0;
            if (sscanf(p, "step %d %257s %d", &step_index, hex, &ntop) != 3) {
                TEST_ASSERT(!"bad vector step line");
                return false;
            }
            TEST_ASSERT(step_index >= 0 && step_index < vc->nsteps);
            TEST_ASSERT(ntop >= 0 && ntop <= TEST_VEC_MAX_TOP);
            vc->steps[step_index].ntop = ntop;
            TEST_ASSERT(test_hex_to_bytes(hex,
                                          vc->steps[step_index].selected,
                                          TEST_VEC_MAX_TOKEN_BYTES,
                                          &vc->steps[step_index].selected_len));
            top_index = 0;
            continue;
        }

        if (!strncmp(p, "top ", 4)) {
            char hex[TEST_VEC_MAX_TOKEN_BYTES * 2 + 2];
            float lp = 0.0f;
            TEST_ASSERT(step_index >= 0 && step_index < vc->nsteps);
            TEST_ASSERT(top_index < vc->steps[step_index].ntop);
            if (sscanf(p, "top %257s %f", hex, &lp) != 2) {
                TEST_ASSERT(!"bad vector top line");
                return false;
            }
            test_vec_top *top = &vc->steps[step_index].top[top_index++];
            top->logprob = lp;
            TEST_ASSERT(test_hex_to_bytes(hex, top->bytes,
                                          TEST_VEC_MAX_TOKEN_BYTES, &top->len));
            continue;
        }

        TEST_ASSERT(!"unexpected vector line");
        return false;
    }

    TEST_ASSERT(!"unterminated vector case");
    return false;
}

static void test_logprob_vector_case(ds4_engine *engine, const test_vec_case *vc) {
    char *prompt_text = test_read_file(vc->prompt_path);
    TEST_ASSERT(prompt_text != NULL);
    if (!prompt_text) return;

    ds4_tokens prompt = {0};
    ds4_encode_chat_prompt(engine, "", prompt_text, DS4_THINK_NONE, &prompt);
    free(prompt_text);

    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, vc->ctx) == 0);
    if (!session) {
        ds4_tokens_free(&prompt);
        return;
    }

    char err[160];
    TEST_ASSERT(ds4_session_sync(session, &prompt, err, sizeof(err)) == 0);

    ds4_token_score scores[20];
    for (int i = 0; i < vc->nsteps; i++) {
        const test_vec_step *step = &vc->steps[i];
        int nscore = ds4_session_top_logprobs(session, scores, 20);
        int token = ds4_session_argmax(session);
        if (!test_token_bytes_equal(engine, token, step->selected, step->selected_len)) {
            fprintf(stderr, "ds4-test: vector %s step %d selected token mismatch\n",
                    vc->id, i);
            TEST_ASSERT(false);
        }

        for (int t = 0; t < step->ntop; t++) {
            bool found = false;
            float local_lp = 0.0f;
            for (int j = 0; j < nscore; j++) {
                if (scores[j].id < 0) continue;
                if (test_token_bytes_equal(engine, scores[j].id,
                                           step->top[t].bytes,
                                           step->top[t].len)) {
                    found = true;
                    local_lp = scores[j].logprob;
                    break;
                }
            }
            if (!found) {
                fprintf(stderr, "ds4-test: vector %s step %d official top token missing locally\n",
                        vc->id, i);
                TEST_ASSERT(false);
            } else if (fabsf(local_lp - step->top[t].logprob) > 4.0f) {
                fprintf(stderr,
                        "ds4-test: vector %s step %d logprob delta too high: local=%g official=%g\n",
                        vc->id, i, local_lp, step->top[t].logprob);
                TEST_ASSERT(false);
            }
        }

        if (i + 1 < vc->nsteps) {
            TEST_ASSERT(ds4_session_eval(session, token, err, sizeof(err)) == 0);
        }
    }

    ds4_session_free(session);
    ds4_tokens_free(&prompt);
}

static bool test_logprob_vector_case_disabled(const test_vec_case *vc) {
    /*
     * This one long-context vector currently matches the public DeepSeek API less
     * after adding the official Hadamard+FP4 indexer path.  The public official
     * implementation and the API appear to disagree here; the official graph has
     * slightly lower local perplexity on the A/B check we ran, so DS4 keeps that
     * implementation and only excludes this brittle API fixture for now.
     */
    return !strcmp(vc->id, "long_memory_archive");
}

static void test_official_logprob_vectors_run(const char *case_filter) {
    const char *path = getenv("DS4_TEST_VECTOR_FILE");
    if (!path || !path[0]) path = "tests/test-vectors/official.vec";
    FILE *fp = fopen(path, "rb");
    TEST_ASSERT(fp != NULL);
    if (!fp) return;

    char *saved_prefill_chunk = test_save_env("DS4_METAL_PREFILL_CHUNK");
    char *saved_disable_metal4 = test_save_env("DS4_METAL_DISABLE_METAL4");
    test_streaming_prefill_env saved_canonical_streaming_prefill =
        test_force_canonical_streaming_prefill();
    setenv("DS4_METAL_PREFILL_CHUNK", "2048", 1);
    if (getenv("DS4_TEST_LOGPROB_AUTO_METAL") == NULL) {
        setenv("DS4_METAL_DISABLE_METAL4", "1", 1);
    } else {
        unsetenv("DS4_METAL_DISABLE_METAL4");
    }
    ds4_engine *engine = test_open_engine(false);
    if (!engine) {
        test_restore_canonical_streaming_prefill(saved_canonical_streaming_prefill);
        test_restore_env("DS4_METAL_DISABLE_METAL4", saved_disable_metal4);
        test_restore_env("DS4_METAL_PREFILL_CHUNK", saved_prefill_chunk);
        fclose(fp);
        return;
    }

    test_vec_case vc;
    int ran = 0;
    while (test_read_vector_case(fp, &vc)) {
        if (!test_fill_vector_case(fp, &vc)) break;
        if (case_filter && case_filter[0] && strcmp(vc.id, case_filter)) {
            continue;
        }
        if (test_logprob_vector_case_disabled(&vc)) {
            fprintf(stderr, "ds4-test: vector %s skipped (API/official graph mismatch)\n",
                    vc.id);
            continue;
        }
        fprintf(stderr, "ds4-test: vector %s\n", vc.id);
        test_logprob_vector_case(engine, &vc);
        ran++;
    }
    TEST_ASSERT(!case_filter || !case_filter[0] || ran == 1);
    ds4_engine_close(engine);
    test_restore_canonical_streaming_prefill(saved_canonical_streaming_prefill);
    test_restore_env("DS4_METAL_DISABLE_METAL4", saved_disable_metal4);
    test_restore_env("DS4_METAL_PREFILL_CHUNK", saved_prefill_chunk);
    fclose(fp);
}

static void test_official_logprob_vectors(void) {
    test_official_logprob_vectors_run(NULL);
}

static void test_metal_ssd_streaming_cache_pressure(void) {
#ifndef __APPLE__
    fprintf(stderr,
            "ds4-test: Metal SSD streaming cache-pressure repro skipped "
            "(Metal-only)\n");
#else
    /*
     * Regression repro for GitHub issue #384.
     *
     * The bug needs the Metal SSD-streaming decode layer-batch path and a small
     * routed-expert cache. Under pressure, a cache entry referenced by an
     * already-encoded-but-not-yet-executed layer can be reused for a later
     * layer in the same command buffer, producing deterministic wrong logits.
     */
    char *saved_streaming = test_save_env("DS4_TEST_SSD_STREAMING");
    char *saved_cache_gb = test_save_env("DS4_TEST_SSD_STREAMING_CACHE_GB");
    char *saved_cache_experts =
        test_save_env("DS4_TEST_SSD_STREAMING_CACHE_EXPERTS");
    char *saved_disable_layer_batch =
        test_save_env("DS4_METAL_DISABLE_STREAMING_LAYER_BATCH");
    char *saved_disable_static_decode =
        test_save_env("DS4_METAL_DISABLE_STREAMING_STATIC_DECODE_MAP");
    char *saved_one_stage =
        test_save_env("DS4_METAL_MOE_ONE_STAGE_PROFILE");

    setenv("DS4_TEST_SSD_STREAMING", "1", 1);
    setenv("DS4_TEST_SSD_STREAMING_CACHE_GB", "16", 1);
    unsetenv("DS4_TEST_SSD_STREAMING_CACHE_EXPERTS");
    unsetenv("DS4_METAL_DISABLE_STREAMING_LAYER_BATCH");
    unsetenv("DS4_METAL_DISABLE_STREAMING_STATIC_DECODE_MAP");
    unsetenv("DS4_METAL_MOE_ONE_STAGE_PROFILE");

    fprintf(stderr,
            "ds4-test: Metal SSD streaming cache-pressure repro "
            "(16GiB cache, layer-batched decode, short_code_completion)\n");
    test_official_logprob_vectors_run("short_code_completion");

    test_restore_env("DS4_METAL_MOE_ONE_STAGE_PROFILE", saved_one_stage);
    test_restore_env("DS4_METAL_DISABLE_STREAMING_STATIC_DECODE_MAP",
                     saved_disable_static_decode);
    test_restore_env("DS4_METAL_DISABLE_STREAMING_LAYER_BATCH",
                     saved_disable_layer_batch);
    test_restore_env("DS4_TEST_SSD_STREAMING_CACHE_EXPERTS",
                     saved_cache_experts);
    test_restore_env("DS4_TEST_SSD_STREAMING_CACHE_GB", saved_cache_gb);
    test_restore_env("DS4_TEST_SSD_STREAMING", saved_streaming);
#endif
}

static void test_logits_topk(const float *logits, int n, int *out, int k);
static bool test_topk_contains(const int *top, int k, int id);

#define TEST_LOCAL_GOLDEN_MAX_TOP 128

typedef struct {
    int id;
    float logit;
} test_local_golden_top;

typedef struct {
    char id[96];
    char mode[16];
    char prompt_path[512];
    int ctx;
    int frontier;
    int ntop;
    test_local_golden_top top[TEST_LOCAL_GOLDEN_MAX_TOP];
} test_local_golden_case;

static bool test_read_local_golden_case(FILE *fp, test_local_golden_case *tc) {
    char line[2048];
    memset(tc, 0, sizeof(*tc));
    while (fgets(line, sizeof(line), fp)) {
        char *p = test_trim_line(line);
        if (!p[0] || p[0] == '#') continue;
        if (sscanf(p, "case %95s %15s %d %d %511s %d",
                   tc->id, tc->mode, &tc->ctx, &tc->frontier,
                   tc->prompt_path, &tc->ntop) == 6) {
            TEST_ASSERT(tc->ctx > tc->frontier);
            TEST_ASSERT(tc->frontier > 0);
            TEST_ASSERT(tc->ntop > 0 && tc->ntop <= TEST_LOCAL_GOLDEN_MAX_TOP);
            return true;
        }
        TEST_ASSERT(!"unexpected line before local golden case");
        return false;
    }
    return false;
}

static bool test_fill_local_golden_case(FILE *fp, test_local_golden_case *tc) {
    char line[2048];
    int seen = 0;
    while (fgets(line, sizeof(line), fp)) {
        char *p = test_trim_line(line);
        if (!p[0] || p[0] == '#') continue;
        if (!strcmp(p, "end")) {
            TEST_ASSERT(seen == tc->ntop);
            return seen == tc->ntop;
        }
        int rank = -1;
        int id = -1;
        float logit = 0.0f;
        if (sscanf(p, "top %d %d %f", &rank, &id, &logit) != 3) {
            TEST_ASSERT(!"bad local golden top line");
            return false;
        }
        TEST_ASSERT(rank == seen);
        TEST_ASSERT(seen < tc->ntop);
        if (seen >= tc->ntop) return false;
        tc->top[seen].id = id;
        tc->top[seen].logit = logit;
        seen++;
    }
    TEST_ASSERT(!"unterminated local golden case");
    return false;
}

static int test_local_golden_overlap(const test_local_golden_case *tc,
                                     const int *cand_top,
                                     int n) {
    int overlap = 0;
    if (n > tc->ntop) n = tc->ntop;
    for (int i = 0; i < n; i++) {
        if (test_topk_contains(cand_top, n, tc->top[i].id)) overlap++;
    }
    return overlap;
}

static float test_local_golden_max_abs(const test_local_golden_case *tc,
                                       const float *cand_logits,
                                       int n) {
    float max_abs = 0.0f;
    if (n > tc->ntop) n = tc->ntop;
    for (int i = 0; i < n; i++) {
        const int id = tc->top[i].id;
        if (id < 0) continue;
        const float abs_delta = fabsf(cand_logits[id] - tc->top[i].logit);
        if (abs_delta > max_abs) max_abs = abs_delta;
    }
    return max_abs;
}

static void test_local_golden_case_run(ds4_engine *engine,
                                       const test_local_golden_case *tc) {
    char *prompt_text = test_read_file(tc->prompt_path);
    TEST_ASSERT(prompt_text != NULL);
    if (!prompt_text) return;

    ds4_tokens prompt = {0};
    if (!strcmp(tc->mode, "text")) {
        ds4_tokenize_text(engine, prompt_text, &prompt);
    } else if (!strcmp(tc->mode, "rendered")) {
        ds4_tokenize_rendered_chat(engine, prompt_text, &prompt);
    } else if (!strcmp(tc->mode, "chat")) {
        ds4_encode_chat_prompt(engine, "", prompt_text, DS4_THINK_NONE, &prompt);
    } else {
        TEST_ASSERT(!"unknown local golden prompt mode");
    }
    free(prompt_text);
    TEST_ASSERT(prompt.len >= tc->frontier);
    if (prompt.len < tc->frontier) {
        ds4_tokens_free(&prompt);
        return;
    }

    ds4_tokens prefix = {
        .v = prompt.v,
        .len = tc->frontier,
        .cap = tc->frontier,
    };

    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, tc->ctx) == 0);
    if (!session) {
        ds4_tokens_free(&prompt);
        return;
    }

    char err[160];
    TEST_ASSERT(ds4_session_sync(session, &prefix, err, sizeof(err)) == 0);

    const int vocab = ds4_engine_vocab_size(engine);
    float *cand_logits = malloc((size_t)vocab * sizeof(cand_logits[0]));
    TEST_ASSERT(cand_logits != NULL);
    if (cand_logits &&
        ds4_session_copy_logits(session, cand_logits, vocab) == vocab) {
        int cand_top[TEST_LOCAL_GOLDEN_MAX_TOP];
        const int ntop = tc->ntop < TEST_LOCAL_GOLDEN_MAX_TOP ?
                         tc->ntop : TEST_LOCAL_GOLDEN_MAX_TOP;
        test_logits_topk(cand_logits, vocab, cand_top, ntop);

        const int top5_overlap = test_local_golden_overlap(tc, cand_top, 5);
        const int top20_overlap = test_local_golden_overlap(tc, cand_top, 20);
        const int top64_overlap = test_local_golden_overlap(tc, cand_top, 64);
        const float top20_max_abs =
            test_local_golden_max_abs(tc, cand_logits, 20);

        fprintf(stderr,
                "ds4-test: local golden %s top1 ref=%d cand=%d "
                "top5_overlap=%d/5 top20_overlap=%d/20 top64_overlap=%d/64 "
                "top20_max_abs=%g\n",
                tc->id, tc->top[0].id, cand_top[0],
                top5_overlap, top20_overlap, top64_overlap, top20_max_abs);

        /*
         * This is intentionally tolerant: it is meant to catch substantial
         * backend drift (wrong tiling, skipped work, bad dispatch), not tiny
         * floating-point differences from otherwise sane kernel changes.
         */
        TEST_ASSERT(cand_top[0] == tc->top[0].id);
        TEST_ASSERT(top5_overlap >= 4);
        TEST_ASSERT(top20_overlap >= 15);
        TEST_ASSERT(top64_overlap >= 40);
        TEST_ASSERT(top20_max_abs <= 8.0f);
    } else {
        TEST_ASSERT(false);
    }

    free(cand_logits);
    ds4_session_free(session);
    ds4_tokens_free(&prompt);
}

static void test_local_golden_vectors(void) {
    const char *path = getenv("DS4_TEST_LOCAL_GOLDEN_FILE");
    if (!path || !path[0]) path = "tests/test-vectors/local-golden.vec";
    FILE *fp = fopen(path, "rb");
    TEST_ASSERT(fp != NULL);
    if (!fp) return;

    char *saved_prefill_chunk = test_save_env("DS4_METAL_PREFILL_CHUNK");
    char *saved_disable_metal4 = test_save_env("DS4_METAL_DISABLE_METAL4");
    char *saved_moe_tile_max = test_save_env("DS4_METAL_MOE_TILE_MAX");
    test_streaming_prefill_env saved_canonical_streaming_prefill =
        test_force_canonical_streaming_prefill();
    setenv("DS4_METAL_PREFILL_CHUNK", "4096", 1);
    setenv("DS4_METAL_DISABLE_METAL4", "1", 1);
    unsetenv("DS4_METAL_MOE_TILE_MAX");

    ds4_engine *engine = test_open_engine(false);
    if (!engine) {
        test_restore_canonical_streaming_prefill(saved_canonical_streaming_prefill);
        test_restore_env("DS4_METAL_MOE_TILE_MAX", saved_moe_tile_max);
        test_restore_env("DS4_METAL_DISABLE_METAL4", saved_disable_metal4);
        test_restore_env("DS4_METAL_PREFILL_CHUNK", saved_prefill_chunk);
        fclose(fp);
        return;
    }

    test_local_golden_case tc;
    while (test_read_local_golden_case(fp, &tc)) {
        if (!test_fill_local_golden_case(fp, &tc)) break;
        test_local_golden_case_run(engine, &tc);
    }

    ds4_engine_close(engine);
    test_restore_canonical_streaming_prefill(saved_canonical_streaming_prefill);
    test_restore_env("DS4_METAL_MOE_TILE_MAX", saved_moe_tile_max);
    test_restore_env("DS4_METAL_DISABLE_METAL4", saved_disable_metal4);
    test_restore_env("DS4_METAL_PREFILL_CHUNK", saved_prefill_chunk);
    fclose(fp);
}

#define TEST_MPP_EQ_MAX_CASES 8
#define TEST_MPP_EQ_TOPK 20
#define TEST_MPP_EQ_TOP5 5
#define TEST_MPP_EQ_DELTAS 5

typedef struct {
    char id[96];
    int ctx;
    int vocab_size;
    int gen_steps;
    ds4_tokens prompt;
    float *ref_logits;
    int ref_gen[TEST_VEC_MAX_STEPS];
    int ref_gen_len;
} test_mpp_eq_case;

typedef struct {
    int ref_top1;
    int cand_top1;
    int overlap;
    int top5_overlap;
    int max_rank_delta;
    int nonfinite;
    float rms;
    float max_abs;
    float top20_max_abs;
    bool same_top1;
    bool pass;
} test_mpp_eq_result;

typedef struct {
    const char *label;
    int cases;
    int capture_failures;
    int logits_failures;
    int greedy_failures;
    int top1_mismatches;
    int min_overlap;
    int min_top5_overlap;
    int worst_rank_delta;
    float worst_rms;
    float worst_max_abs;
    float worst_top20_max_abs;
} test_mpp_eq_summary;

static void test_mpp_eq_case_free(test_mpp_eq_case *tc) {
    if (!tc) return;
    ds4_tokens_free(&tc->prompt);
    free(tc->ref_logits);
    memset(tc, 0, sizeof(*tc));
}

static void test_logits_topk(const float *logits, int n, int *out, int k) {
    for (int i = 0; i < k; i++) out[i] = -1;
    for (int id = 0; id < n; id++) {
        const float v = logits[id];
        if (!isfinite(v)) continue;
        for (int j = 0; j < k; j++) {
            if (out[j] < 0 || v > logits[out[j]]) {
                for (int l = k - 1; l > j; l--) out[l] = out[l - 1];
                out[j] = id;
                break;
            }
        }
    }
}

static bool test_topk_contains(const int *top, int k, int id) {
    for (int i = 0; i < k; i++) {
        if (top[i] == id) return true;
    }
    return false;
}

static int test_topk_rank(const int *top, int k, int id) {
    for (int i = 0; i < k; i++) {
        if (top[i] == id) return i;
    }
    return -1;
}

static void test_note_delta(int *ids, float *ref_vals, float *cand_vals,
                            float *abs_vals, int id, float ref, float cand) {
    const float abs_delta = fabsf(cand - ref);
    for (int i = 0; i < TEST_MPP_EQ_DELTAS; i++) {
        if (ids[i] < 0 || abs_delta > abs_vals[i]) {
            for (int j = TEST_MPP_EQ_DELTAS - 1; j > i; j--) {
                ids[j] = ids[j - 1];
                ref_vals[j] = ref_vals[j - 1];
                cand_vals[j] = cand_vals[j - 1];
                abs_vals[j] = abs_vals[j - 1];
            }
            ids[i] = id;
            ref_vals[i] = ref;
            cand_vals[i] = cand;
            abs_vals[i] = abs_delta;
            return;
        }
    }
}

static float test_top_union_max_abs(const float *ref, const float *cand,
                                    const int *ref_top, const int *cand_top, int k) {
    float max_abs = 0.0f;
    for (int i = 0; i < k; i++) {
        if (ref_top[i] >= 0) {
            const float d = fabsf(cand[ref_top[i]] - ref[ref_top[i]]);
            if (d > max_abs) max_abs = d;
        }
        if (cand_top[i] >= 0 && !test_topk_contains(ref_top, k, cand_top[i])) {
            const float d = fabsf(cand[cand_top[i]] - ref[cand_top[i]]);
            if (d > max_abs) max_abs = d;
        }
    }
    return max_abs;
}

/*
 * Metal4/TensorOps equivalence is a smoke test, not a demand for bitwise local
 * logits.  Tensor kernels change precision and reduction order, so the useful
 * invariant here is: no NaNs, same first greedy token, and same short greedy
 * continuation.  Larger logit drift is still printed so it can be compared with
 * official API-vector and long-context recall gates.
 */
static test_mpp_eq_result test_compare_mpp_logits(const test_mpp_eq_case *tc,
                                                  const float *cand_logits,
                                                  bool assert_thresholds) {
    int ref_top[TEST_MPP_EQ_TOPK];
    int cand_top[TEST_MPP_EQ_TOPK];
    test_logits_topk(tc->ref_logits, tc->vocab_size, ref_top, TEST_MPP_EQ_TOPK);
    test_logits_topk(cand_logits, tc->vocab_size, cand_top, TEST_MPP_EQ_TOPK);

    int overlap = 0;
    int top5_overlap = 0;
    int max_rank_delta = 0;
    for (int i = 0; i < TEST_MPP_EQ_TOPK; i++) {
        const int cand_rank = test_topk_rank(cand_top, TEST_MPP_EQ_TOPK, ref_top[i]);
        if (ref_top[i] >= 0 && cand_rank >= 0) {
            overlap++;
            const int rank_delta = abs(cand_rank - i);
            if (rank_delta > max_rank_delta) max_rank_delta = rank_delta;
        }
        if (i < TEST_MPP_EQ_TOP5 &&
            ref_top[i] >= 0 &&
            test_topk_contains(cand_top, TEST_MPP_EQ_TOP5, ref_top[i])) {
            top5_overlap++;
        }
    }

    double sumsq = 0.0;
    float max_abs = 0.0f;
    int nonfinite = 0;
    int delta_ids[TEST_MPP_EQ_DELTAS];
    float delta_ref[TEST_MPP_EQ_DELTAS];
    float delta_cand[TEST_MPP_EQ_DELTAS];
    float delta_abs[TEST_MPP_EQ_DELTAS];
    for (int i = 0; i < TEST_MPP_EQ_DELTAS; i++) {
        delta_ids[i] = -1;
        delta_ref[i] = 0.0f;
        delta_cand[i] = 0.0f;
        delta_abs[i] = 0.0f;
    }

    for (int i = 0; i < tc->vocab_size; i++) {
        if (!isfinite(tc->ref_logits[i]) || !isfinite(cand_logits[i])) {
            nonfinite++;
            continue;
        }
        const float delta = cand_logits[i] - tc->ref_logits[i];
        const float abs_delta = fabsf(delta);
        if (abs_delta > max_abs) max_abs = abs_delta;
        sumsq += (double)delta * (double)delta;
        test_note_delta(delta_ids, delta_ref, delta_cand, delta_abs,
                        (int)i, tc->ref_logits[i], cand_logits[i]);
    }

    const float rms = (float)sqrt(sumsq / (double)tc->vocab_size);
    const float top_abs = test_top_union_max_abs(tc->ref_logits, cand_logits,
                                                 ref_top, cand_top, TEST_MPP_EQ_TOPK);
    const bool same_top1 = ref_top[0] >= 0 && ref_top[0] == cand_top[0];
    test_mpp_eq_result result = {
        .ref_top1 = ref_top[0],
        .cand_top1 = cand_top[0],
        .overlap = overlap,
        .top5_overlap = top5_overlap,
        .max_rank_delta = max_rank_delta,
        .nonfinite = nonfinite,
        .rms = rms,
        .max_abs = max_abs,
        .top20_max_abs = top_abs,
        .same_top1 = same_top1,
        .pass = nonfinite == 0 && same_top1,
    };

    fprintf(stderr,
            "ds4-test: Tensor equivalence %s top1 ref=%d cand=%d top5_overlap=%d/%d overlap=%d/%d max_rank_delta=%d rms=%g max_abs=%g top20_max_abs=%g\n",
            tc->id, ref_top[0], cand_top[0],
            top5_overlap, TEST_MPP_EQ_TOP5,
            overlap, TEST_MPP_EQ_TOPK,
            max_rank_delta, rms, max_abs, top_abs);
    fprintf(stderr, "ds4-test: Tensor equivalence %s largest deltas:", tc->id);
    for (int i = 0; i < TEST_MPP_EQ_DELTAS && delta_ids[i] >= 0; i++) {
        fprintf(stderr, " id=%d ref=%g cand=%g abs=%g",
                delta_ids[i], delta_ref[i], delta_cand[i], delta_abs[i]);
    }
    fputc('\n', stderr);

    if (assert_thresholds) {
        TEST_ASSERT(nonfinite == 0);
        TEST_ASSERT(same_top1);
    }
    return result;
}

static bool test_mpp_capture(ds4_engine *engine, const test_mpp_eq_case *tc,
                             float *logits, int *gen, int *gen_len) {
    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, tc->ctx) == 0);
    if (!session) return false;

    char err[160];
    bool ok = ds4_session_sync(session, &tc->prompt, err, sizeof(err)) == 0;
    TEST_ASSERT(ok);
    if (ok) {
        ok = ds4_session_copy_logits(session, logits, tc->vocab_size) == tc->vocab_size;
        TEST_ASSERT(ok);
    }

    int n = 0;
    while (ok && n < tc->gen_steps) {
        const int token = ds4_session_argmax(session);
        gen[n++] = token;
        if (n < tc->gen_steps && ds4_session_eval(session, token, err, sizeof(err)) != 0) {
            ok = false;
            TEST_ASSERT(false);
        }
    }
    *gen_len = n;

    ds4_session_free(session);
    return ok;
}

static bool test_mpp_capture_logits_only(ds4_engine *engine,
                                         const test_mpp_eq_case *tc,
                                         float *logits) {
    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, tc->ctx) == 0);
    if (!session) return false;

    char err[160];
    bool ok = ds4_session_sync(session, &tc->prompt, err, sizeof(err)) == 0;
    TEST_ASSERT(ok);
    if (ok) {
        ok = ds4_session_copy_logits(session, logits, tc->vocab_size) == tc->vocab_size;
        TEST_ASSERT(ok);
    }

    ds4_session_free(session);
    return ok;
}

static bool test_mpp_eq_case_selected(const char *id) {
    const char *filter = getenv("DS4_TEST_MPP_EQ_CASE");
    if (!filter || !filter[0]) return true;

    char buf[256];
    snprintf(buf, sizeof(buf), "%s", filter);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        tok = test_trim_line(tok);
        if (tok[0] && strstr(id, tok)) return true;
    }
    return false;
}

static int test_load_mpp_cases(ds4_engine *engine, test_mpp_eq_case *cases, int cap) {
    const char *path = getenv("DS4_TEST_VECTOR_FILE");
    if (!path || !path[0]) path = "tests/test-vectors/official.vec";
    FILE *fp = fopen(path, "rb");
    TEST_ASSERT(fp != NULL);
    if (!fp) return 0;

    int ncase = 0;
    test_vec_case vc;
    while (ncase < cap && test_read_vector_case(fp, &vc)) {
        if (!test_fill_vector_case(fp, &vc)) break;
        if (!test_mpp_eq_case_selected(vc.id)) continue;
        char *prompt_text = test_read_file(vc.prompt_path);
        TEST_ASSERT(prompt_text != NULL);
        if (!prompt_text) continue;

        test_mpp_eq_case *tc = &cases[ncase++];
        snprintf(tc->id, sizeof(tc->id), "%s", vc.id);
        tc->ctx = vc.ctx;
        tc->vocab_size = ds4_engine_vocab_size(engine);
        tc->gen_steps = vc.nsteps < TEST_VEC_MAX_STEPS ? vc.nsteps : TEST_VEC_MAX_STEPS;
        ds4_encode_chat_prompt(engine, "", prompt_text, DS4_THINK_NONE, &tc->prompt);
        free(prompt_text);
        TEST_ASSERT(tc->prompt.len > 0);
    }
    fclose(fp);
    return ncase;
}

static void test_mpp_summary_init(test_mpp_eq_summary *summary, const char *label) {
    memset(summary, 0, sizeof(*summary));
    summary->label = label;
    summary->min_overlap = TEST_MPP_EQ_TOPK;
    summary->min_top5_overlap = TEST_MPP_EQ_TOP5;
}

static void test_mpp_summary_note_logits(test_mpp_eq_summary *summary,
                                         const test_mpp_eq_result *result) {
    if (!result->pass) summary->logits_failures++;
    if (!result->same_top1) summary->top1_mismatches++;
    if (result->overlap < summary->min_overlap) summary->min_overlap = result->overlap;
    if (result->top5_overlap < summary->min_top5_overlap) {
        summary->min_top5_overlap = result->top5_overlap;
    }
    if (result->max_rank_delta > summary->worst_rank_delta) {
        summary->worst_rank_delta = result->max_rank_delta;
    }
    if (result->rms > summary->worst_rms) summary->worst_rms = result->rms;
    if (result->max_abs > summary->worst_max_abs) summary->worst_max_abs = result->max_abs;
    if (result->top20_max_abs > summary->worst_top20_max_abs) {
        summary->worst_top20_max_abs = result->top20_max_abs;
    }
}

static void test_mpp_summary_print(const test_mpp_eq_summary *summary) {
    fprintf(stderr,
            "ds4-test: Tensor summary route=%s cases=%d capture_fail=%d logits_fail=%d greedy_fail=%d top1_mismatch=%d min_top5_overlap=%d/%d min_overlap=%d/%d worst_rank_delta=%d worst_rms=%g worst_max_abs=%g worst_top20_max_abs=%g\n",
            summary->label,
            summary->cases,
            summary->capture_failures,
            summary->logits_failures,
            summary->greedy_failures,
            summary->top1_mismatches,
            summary->min_top5_overlap,
            TEST_MPP_EQ_TOP5,
            summary->min_overlap,
            TEST_MPP_EQ_TOPK,
            summary->worst_rank_delta,
            summary->worst_rms,
            summary->worst_max_abs,
            summary->worst_top20_max_abs);
}

static void test_run_mpp_candidate(const char *label,
                                   test_mpp_eq_case *cases,
                                   int ncase) {
    fprintf(stderr, "ds4-test: Tensor equivalence candidate route=%s\n", label);
    test_mpp_eq_summary summary;
    test_mpp_summary_init(&summary, label);
    ds4_engine *cand_engine = test_open_engine(false);
    if (cand_engine) {
        const int vocab_size = ncase > 0 ? cases[0].vocab_size : 0;
        float *cand_logits = malloc((size_t)vocab_size * sizeof(cand_logits[0]));
        TEST_ASSERT(cand_logits != NULL);
        if (cand_logits) {
            for (int i = 0; i < ncase; i++) {
                test_mpp_eq_case *tc = &cases[i];
                if (!tc->ref_logits) continue;
                int cand_gen[TEST_VEC_MAX_STEPS] = {0};
                int cand_gen_len = 0;
                if (!test_mpp_capture(cand_engine, tc, cand_logits, cand_gen, &cand_gen_len)) {
                    summary.capture_failures++;
                    continue;
                }
                summary.cases++;
                test_mpp_eq_result result = test_compare_mpp_logits(tc, cand_logits, true);
                test_mpp_summary_note_logits(&summary, &result);
                TEST_ASSERT(cand_gen_len == tc->ref_gen_len);
                if (cand_gen_len != tc->ref_gen_len) summary.greedy_failures++;
                for (int j = 0; j < tc->ref_gen_len && j < cand_gen_len; j++) {
                    if (cand_gen[j] != tc->ref_gen[j]) {
                        fprintf(stderr,
                                "ds4-test: Tensor equivalence %s greedy token mismatch step=%d ref=%d cand=%d\n",
                                tc->id, j, tc->ref_gen[j], cand_gen[j]);
                        summary.greedy_failures++;
                    }
                    TEST_ASSERT(cand_gen[j] == tc->ref_gen[j]);
                }
            }
            free(cand_logits);
        }
        ds4_engine_close(cand_engine);
    }
    test_mpp_summary_print(&summary);
}

static void test_metal_mpp_equivalence(void) {
    test_close_engines();

    test_mpp_eq_case cases[TEST_MPP_EQ_MAX_CASES];
    memset(cases, 0, sizeof(cases));

    char *saved_disable_metal4 = test_save_env("DS4_METAL_DISABLE_METAL4");
    setenv("DS4_METAL_DISABLE_METAL4", "1", 1);
    ds4_engine *ref_engine = test_open_engine(false);
    if (!ref_engine) {
        test_restore_env("DS4_METAL_DISABLE_METAL4", saved_disable_metal4);
        return;
    }

    const int ncase = test_load_mpp_cases(ref_engine, cases, TEST_MPP_EQ_MAX_CASES);
    TEST_ASSERT(ncase > 0);
    for (int i = 0; i < ncase; i++) {
        test_mpp_eq_case *tc = &cases[i];
        tc->ref_logits = malloc((size_t)tc->vocab_size * sizeof(tc->ref_logits[0]));
        TEST_ASSERT(tc->ref_logits != NULL);
        if (!tc->ref_logits) continue;
        TEST_ASSERT(test_mpp_capture(ref_engine, tc,
                                     tc->ref_logits,
                                     tc->ref_gen,
                                     &tc->ref_gen_len));
    }
    ds4_engine_close(ref_engine);
    test_restore_env("DS4_METAL_DISABLE_METAL4", saved_disable_metal4);

    test_run_mpp_candidate("auto", cases, ncase);

    for (int i = 0; i < ncase; i++) test_mpp_eq_case_free(&cases[i]);
}

static void test_streaming_decode_prefill_correctness(void) {
    test_close_engines();
    if (!test_env_bool("DS4_TEST_SSD_STREAMING")) {
        fprintf(stderr,
                "ds4-test: streaming decode-prefill correctness skipped "
                "(set DS4_TEST_SSD_STREAMING=1 to enable)\n");
        return;
    }

    test_mpp_eq_case cases[TEST_MPP_EQ_MAX_CASES];
    memset(cases, 0, sizeof(cases));

    test_streaming_prefill_env saved_canonical_streaming_prefill =
        test_force_canonical_streaming_prefill();

    ds4_engine *ref_engine = test_open_engine(false);
    if (!ref_engine) {
        test_restore_canonical_streaming_prefill(saved_canonical_streaming_prefill);
        return;
    }

    const int ncase = test_load_mpp_cases(ref_engine, cases, TEST_MPP_EQ_MAX_CASES);
    TEST_ASSERT(ncase > 0);
    for (int i = 0; i < ncase; i++) {
        test_mpp_eq_case *tc = &cases[i];
        tc->ref_logits = malloc((size_t)tc->vocab_size * sizeof(tc->ref_logits[0]));
        TEST_ASSERT(tc->ref_logits != NULL);
        if (!tc->ref_logits) continue;
        TEST_ASSERT(test_mpp_capture(ref_engine, tc,
                                     tc->ref_logits,
                                     tc->ref_gen,
                                     &tc->ref_gen_len));
    }
    ds4_engine_close(ref_engine);

    unsetenv("DS4_METAL_DISABLE_STREAMING_COLD_DECODE_PREFILL");
    unsetenv("DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR");

    ds4_engine *cand_engine = test_open_engine(false);
    if (cand_engine) {
        for (int i = 0; i < ncase; i++) {
            test_mpp_eq_case *tc = &cases[i];
            if (!tc->ref_logits) continue;

            float *cand_cold = malloc((size_t)tc->vocab_size * sizeof(cand_cold[0]));
            float *cand_warm_a = malloc((size_t)tc->vocab_size * sizeof(cand_warm_a[0]));
            float *cand_warm_b = malloc((size_t)tc->vocab_size * sizeof(cand_warm_b[0]));
            TEST_ASSERT(cand_cold != NULL);
            TEST_ASSERT(cand_warm_a != NULL);
            TEST_ASSERT(cand_warm_b != NULL);
            if (!cand_cold || !cand_warm_a || !cand_warm_b) {
                free(cand_cold);
                free(cand_warm_a);
                free(cand_warm_b);
                continue;
            }

            TEST_ASSERT(test_mpp_capture_logits_only(cand_engine, tc, cand_cold));
            TEST_ASSERT(test_mpp_capture_logits_only(cand_engine, tc, cand_warm_a));
            TEST_ASSERT(test_mpp_capture_logits_only(cand_engine, tc, cand_warm_b));

            test_mpp_eq_result result = test_compare_mpp_logits(tc, cand_cold, false);
            TEST_ASSERT(result.nonfinite == 0);
            TEST_ASSERT(result.top5_overlap >= 2);
            TEST_ASSERT(result.overlap >= 10);
            TEST_ASSERT(result.rms <= 4.0f);
            TEST_ASSERT(result.top20_max_abs <= 12.0f);

            int cold_warm_neq = 0;
            int warm_repeat_neq = 0;
            int repeat_nonfinite = 0;
            float cold_warm_max_abs = 0.0f;
            float warm_repeat_max_abs = 0.0f;
            for (int j = 0; j < tc->vocab_size; j++) {
                if (!isfinite(cand_cold[j]) ||
                    !isfinite(cand_warm_a[j]) ||
                    !isfinite(cand_warm_b[j])) {
                    repeat_nonfinite++;
                    continue;
                }
                const float cold_warm_d = fabsf(cand_cold[j] - cand_warm_a[j]);
                if (cold_warm_d != 0.0f) cold_warm_neq++;
                if (cold_warm_d > cold_warm_max_abs) cold_warm_max_abs = cold_warm_d;
                const float warm_repeat_d = fabsf(cand_warm_a[j] - cand_warm_b[j]);
                if (warm_repeat_d != 0.0f) warm_repeat_neq++;
                if (warm_repeat_d > warm_repeat_max_abs) {
                    warm_repeat_max_abs = warm_repeat_d;
                }
            }
            TEST_ASSERT(repeat_nonfinite == 0);
            TEST_ASSERT(cold_warm_neq == 0);
            TEST_ASSERT(warm_repeat_neq == 0);
            fprintf(stderr,
                    "ds4-test: streaming decode-prefill %s cold_warm_neq=%d "
                    "cold_warm_max_abs=%g warm_repeat_neq=%d "
                    "warm_repeat_max_abs=%g top1 canonical=%d decode=%d\n",
                    tc->id,
                    cold_warm_neq,
                    cold_warm_max_abs,
                    warm_repeat_neq,
                    warm_repeat_max_abs,
                    result.ref_top1,
                    result.cand_top1);

            free(cand_cold);
            free(cand_warm_a);
            free(cand_warm_b);
        }
        ds4_engine_close(cand_engine);
    }

    test_restore_canonical_streaming_prefill(saved_canonical_streaming_prefill);
    for (int i = 0; i < ncase; i++) test_mpp_eq_case_free(&cases[i]);
}

static const char *test_tool_call_request_json(void) {
    return
        "{"
        "\"model\":\"deepseek-v4-flash\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"List the files in the current directory. Use the provided tool; do not answer in prose.\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{"
            "\"name\":\"list_files\","
            "\"description\":\"List files in a directory.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
                "\"path\":{\"type\":\"string\",\"description\":\"Directory path to list.\"}"
            "},\"required\":[\"path\"]}"
        "}}],"
        "\"tool_choice\":\"auto\","
        "\"think\":false,"
        "\"temperature\":0,"
        "\"max_tokens\":256,"
        "\"stream\":false"
        "}";
}

static const char *test_think_recovery_request_json(void) {
    return
        "{"
        "\"model\":\"deepseek-v4-flash\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"List the files in the current directory. Use the provided tool; do not answer in prose.\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{"
            "\"name\":\"list_files\","
            "\"description\":\"List files in a directory.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
                "\"path\":{\"type\":\"string\",\"description\":\"Directory path to list.\"}"
            "},\"required\":[\"path\"]}"
        "}}],"
        "\"tool_choice\":\"auto\","
        "\"think\":true,"
        "\"temperature\":0,"
        "\"max_tokens\":384,"
        "\"stream\":false"
        "}";
}

/* The model sometimes opens a DSML stanza without closing </think> first.
 * The server's forward recovery must force the close plus a fresh stanza
 * opening, after which the model must still complete a valid call.  The
 * malformed prefix is teacher-forced so the regression is deterministic and
 * does not depend on coaxing the model into misbehaving. */
static void test_think_tool_recovery(void) {
    ds4_engine *engine = test_get_engine(false);
    if (!engine) return;

    request r;
    char err[160];
    TEST_ASSERT(parse_chat_request(engine, NULL, test_think_recovery_request_json(),
                                   512, 32768, &r, err, sizeof(err)));

    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, 32768) == 0);
    if (!session) {
        request_free(&r);
        return;
    }
    TEST_ASSERT(ds4_session_sync(session, &r.prompt, err, sizeof(err)) == 0);

    if (getenv("DS4_TEST_RECOVERY_PROBE") != NULL) {
        /* Diagnostic: print the model's natural tool-call turn for this
         * request instead of running the recovery. */
        buf nat = {0};
        uint64_t prng = 7;
        for (int i = 0; i < 300; i++) {
            int token = ds4_session_sample(session, 0.0f, 0, 1.0f, 0.0f, &prng);
            if (token == ds4_token_eos(engine)) break;
            size_t plen = 0;
            char *p = ds4_token_text(engine, token, &plen);
            buf_append(&nat, p, plen);
            free(p);
            bool ps = false, pe = false;
            observe_tool_markers(nat.ptr, &ps, &pe, NULL);
            if (pe) break;
            if (ds4_session_eval(session, token, err, sizeof(err)) != 0) break;
        }
        fprintf(stderr, "ds4-test: natural turn=[%s]\n", nat.ptr ? nat.ptr : "");
        buf_free(&nat);
        ds4_session_free(session);
        request_free(&r);
        test_close_engine(false);
        return;
    }

    thinking_state thinking = thinking_state_from_prompt(&r);
    buf text = {0};
    buf forced = {0};
    if (!thinking.inside) buf_append(&forced, "<think>", 7);
    const char *body =
        "The user wants a directory listing. I will call the "
        "list_files tool right away.\n\n" DS4_TOOL_CALLS_START;
    buf_append(&forced, body, strlen(body));

    server srv;
    memset(&srv, 0, sizeof(srv));
    srv.engine = engine;
    session_slot srv_slot;
    memset(&srv_slot, 0, sizeof(srv_slot));
    srv_slot.session = session;
    srv.slots = &srv_slot;
    srv.nslots = 1;
    srv.cur = &srv_slot;

    /* Replay the malformed prefix exactly as the worker loop would see it:
     * token by token, running the recovery scan after each piece.  The stanza
     * opening spans several tokens, so this also checks that detection does
     * not depend on how the marker happens to be tokenized: recovery must
     * stay quiet on every partial prefix and trigger exactly when the
     * opening completes. */
    ds4_tokens toks = {0};
    ds4_tokenize_rendered_chat(engine, forced.ptr, &toks);
    TEST_ASSERT(toks.len > 1);
    size_t scan_from = 0;
    int completion = 0;
    int rec = 0;
    int triggered_at = -1;
    for (int i = 0; i < toks.len; i++) {
        TEST_ASSERT(ds4_session_eval(session, toks.v[i], err, sizeof(err)) == 0);
        size_t piece_len = 0;
        char *piece = ds4_token_text(engine, toks.v[i], &piece_len);
        buf_append(&text, piece, piece_len);
        thinking_state_feed(&thinking, piece, piece_len);
        free(piece);
        TEST_ASSERT(thinking.inside);
        rec = chat_think_tool_recovery(&srv, &text, &thinking, &scan_from,
                                       &completion, 512, err, sizeof(err));
        TEST_ASSERT(rec >= 0);
        if (rec == 1) {
            triggered_at = i;
            break;
        }
    }
    fprintf(stderr,
            "ds4-test: think-tool-recovery trigger=%d/%d injected_tokens=%d\n",
            triggered_at, toks.len, completion);
    TEST_ASSERT(rec == 1);
    TEST_ASSERT(triggered_at == toks.len - 1);
    ds4_tokens_free(&toks);
    buf_free(&forced);
    TEST_ASSERT(!thinking.inside);
    TEST_ASSERT(completion > 0);
    TEST_ASSERT(text.ptr && text.len >= 10 &&
                !memcmp(text.ptr + text.len - 10, "</think>\n\n", 10));

    /* The model must now complete a valid call on the executable side. */
    uint64_t rng = 123;
    bool decode_ok = true;
    bool saw_start = false;
    bool saw_end = false;
    for (int i = 0; i < 256 && !saw_end; i++) {
        int token = ds4_session_sample(session, 0.0f, 0, 1.0f, 0.0f, &rng);
        if (token == ds4_token_eos(engine)) break;
        size_t piece_len = 0;
        char *piece = ds4_token_text(engine, token, &piece_len);
        buf_append(&text, piece, piece_len);
        free(piece);
        observe_tool_markers(text.ptr, &saw_start, &saw_end, NULL);
        if (saw_end) break;
        if (ds4_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
    }
    fprintf(stderr, "ds4-test: think-tool-recovery continuation=[%s]\n",
            text.ptr ? text.ptr : "");
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(saw_end);

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    bool parsed = parse_generated_message_ex(text.ptr, true,
                                             &content, &reasoning, &calls);
    TEST_ASSERT(parsed);
    TEST_ASSERT(calls.len > 0 && !strcmp(calls.v[0].name, "list_files"));
    TEST_ASSERT(reasoning && strstr(reasoning, "list_files tool right away"));

    fprintf(stderr,
            "ds4-test: think-tool-recovery recovered=%d gen_tokens=%d calls=%d name=%s\n",
            rec, completion, calls.len, calls.len ? calls.v[0].name : "-");

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    buf_free(&text);
    ds4_session_free(session);
    request_free(&r);
    test_close_engine(false);
}

static void test_tool_call_quality_one(bool quality) {
    ds4_engine *engine = test_get_engine(quality);
    if (!engine) return;

    request r;
    char err[160];
    TEST_ASSERT(parse_chat_request(engine, NULL, test_tool_call_request_json(),
                                   512, 32768, &r, err, sizeof(err)));

    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, 32768) == 0);
    if (!session) {
        request_free(&r);
        return;
    }
    TEST_ASSERT(ds4_session_sync(session, &r.prompt, err, sizeof(err)) == 0);

    buf text = {0};
    uint64_t rng = 123;
    bool decode_ok = true;
    bool saw_tool_start = false;
    bool saw_tool_end = false;
    for (int i = 0; i < r.max_tokens; i++) {
        int token = ds4_session_sample(session, r.temperature, r.top_k,
                                       r.top_p, r.min_p, &rng);
        size_t piece_len = 0;
        char *piece = ds4_token_text(engine, token, &piece_len);
        buf_append(&text, piece, piece_len);
        free(piece);
        observe_tool_markers(text.ptr ? text.ptr : "", &saw_tool_start, &saw_tool_end, NULL);
        if (saw_tool_end) break;
        if (ds4_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
    }

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    bool parsed = parse_generated_message_ex(text.ptr ? text.ptr : "",
                                             false, &content, &reasoning, &calls);
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(parsed);
    TEST_ASSERT(calls.len > 0);
    TEST_ASSERT(calls.len > 0 && !strcmp(calls.v[0].name, "list_files"));

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    buf_free(&text);
    ds4_session_free(session);
    request_free(&r);
}

static void test_tool_call_quality(void) {
    fprintf(stderr, "ds4-test: tool-call quality fast path\n");
    test_tool_call_quality_one(false);
    test_close_engine(false);
    fprintf(stderr, "ds4-test: tool-call quality exact path\n");
    test_tool_call_quality_one(true);
    test_close_engine(true);
}

/* Greedy speculative decode: capture committed tokens and the largest accepted
 * chunk, so the caller can confirm the multi-row verify path actually ran. */
static bool test_mtp_capture_speculative(ds4_engine *engine, const ds4_tokens *prompt,
                                         int max_tokens, int *out, int *out_len,
                                         int *max_chunk) {
    *out_len = 0;
    *max_chunk = 0;
    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, 32768) == 0);
    if (!session) return false;

    char err[160];
    bool ok = ds4_session_sync(session, prompt, err, sizeof(err)) == 0;
    TEST_ASSERT(ok);

    const int eos = ds4_token_eos(engine);
    int n = 0;
    bool stop = false;
    while (ok && !stop && n < max_tokens) {
        const int token = ds4_session_argmax(session);
        if (token == eos) break;

        int toks[17]; /* base token + draft depth, which the engine clamps to 16 */
        const int ntok = ds4_session_eval_speculative_argmax(
            session, token, max_tokens - n, eos, toks,
            (int)(sizeof(toks) / sizeof(toks[0])), err, sizeof(err));
        if (ntok < 0) { ok = false; TEST_ASSERT(false); break; }
        if (ntok > *max_chunk) *max_chunk = ntok;

        for (int j = 0; j < ntok; j++) {
            if (toks[j] == eos) { stop = true; break; }
            out[n++] = toks[j];
            if (n >= max_tokens) { stop = true; break; }
        }
    }

    *out_len = n;
    ds4_session_free(session);
    return ok;
}

/* Replay toks[] through plain decode and return the largest gap between a
 * position's argmax logit and the committed token's logit.  Correct speculation
 * commits (near-)argmax tokens (gap ~0); a mis-committed token gives a big gap. */
static bool test_mtp_worst_argmax_gap(ds4_engine *engine, const ds4_tokens *prompt,
                                      const int *toks, int n,
                                      float *worst_gap, int *worst_at) {
    *worst_gap = 0.0f;
    *worst_at = -1;
    ds4_session *session = NULL;
    TEST_ASSERT(ds4_session_create(&session, engine, 32768) == 0);
    if (!session) return false;

    char err[160];
    bool ok = ds4_session_sync(session, prompt, err, sizeof(err)) == 0;
    TEST_ASSERT(ok);

    for (int i = 0; ok && i < n; i++) {
        ds4_token_score best, cur;
        ok = ds4_session_top_logprobs(session, &best, 1) >= 1 &&
             ds4_session_token_logprob(session, toks[i], &cur) == 1;
        TEST_ASSERT(ok);
        if (!ok) break;

        const float gap = best.logit - cur.logit;
        if (gap > *worst_gap) { *worst_gap = gap; *worst_at = i; }
        if (ds4_session_eval(session, toks[i], err, sizeof(err)) != 0) { ok = false; TEST_ASSERT(false); break; }
    }

    ds4_session_free(session);
    return ok;
}

/* Verbatim-copy task: keeps the model confident (a mis-committed token shows as
 * a large argmax gap) and draft acceptance high (so the multi-row verify path is
 * exercised across the generation). */
static const char *test_mtp_copy_prompt(void) {
    return
        "Reproduce the following C code EXACTLY, character for character, "
        "inside a single code block and output nothing else:\n\n"
        "```c\n"
        "static uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) {\n"
        "    if (v < lo) return lo;\n"
        "    if (v > hi) return hi;\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static uint32_t ring_advance(uint32_t pos, uint32_t cap) {\n"
        "    uint32_t next = pos + 1u;\n"
        "    return next >= cap ? 0u : next;\n"
        "}\n"
        "\n"
        "static int scratch_init(scratch *s, uint32_t ctx_size) {\n"
        "    if (ctx_size == 0u) ctx_size = 1u;\n"
        "    s->ctx_size = ctx_size;\n"
        "    s->comp_cap = ctx_size / 4u + 2u;\n"
        "    s->rows = clamp_u32(s->comp_cap, 1u, 4096u);\n"
        "    s->head = 0u;\n"
        "    return s->rows > 0u ? 0 : -1;\n"
        "}\n"
        "```\n";
}

#define TEST_MTP_MAXGEN 256

/* Regression for the swapped top-k arguments in metal_graph_verify_suffix_tops
 * at draft depth > 2.  Replays the committed speculative tokens through plain
 * decode and requires each to be a (near-)argmax: that is the verify invariant,
 * and unlike comparing token streams it tolerates the near-greedy tie
 * divergences.  Needs an MTP head, so it self-skips without DS4_TEST_MTP. */
static void test_mtp_verify_depth(void) {
    ds4_engine *engine = test_get_engine(false);
    if (!engine || !ds4_engine_has_mtp(engine)) {
        fprintf(stderr, "ds4-test: mtp-verify-depth skipped (set DS4_TEST_MTP to an MTP GGUF)\n");
        return;
    }
    TEST_ASSERT(ds4_engine_mtp_draft_tokens(engine) > 2);

    ds4_tokens prompt = {0};
    ds4_chat_begin(engine, &prompt);
    ds4_chat_append_message(engine, &prompt, "user", test_mtp_copy_prompt());
    ds4_chat_append_assistant_prefix(engine, &prompt, DS4_THINK_NONE);
    TEST_ASSERT(prompt.len > 0);

    int *spec = malloc((size_t)TEST_MTP_MAXGEN * sizeof(*spec));
    TEST_ASSERT(spec != NULL);
    if (spec && prompt.len > 0) {
        int nspec = 0, max_chunk = 0;
        const bool ok_spec = test_mtp_capture_speculative(engine, &prompt, TEST_MTP_MAXGEN,
                                                          spec, &nspec, &max_chunk);
        TEST_ASSERT(ok_spec);
        TEST_ASSERT(max_chunk > 1);  /* multi-token chunks committed: the multi-row path ran */
        TEST_ASSERT(nspec > 128);    /* enough output to surface the bug, incl. a spurious-EOS truncation */

        float worst_gap = 0.0f;
        int worst_at = -1;
        const bool ok_check = test_mtp_worst_argmax_gap(engine, &prompt, spec, nspec,
                                                        &worst_gap, &worst_at);
        TEST_ASSERT(ok_check);
        fprintf(stderr, "ds4-test: mtp-verify-depth nspec=%d max_chunk=%d worst_argmax_gap=%.3f at=%d\n",
                nspec, max_chunk, worst_gap, worst_at);
        TEST_ASSERT(worst_gap <= 2.0f);  /* correct: ~0; bug: ~21 on the reference model */
    }

    free(spec);
    ds4_tokens_free(&prompt);
}

#ifdef __APPLE__
#define TEST_METAL_BATCH_MAX_LANES 8

typedef struct {
    ds4_session *session[TEST_METAL_BATCH_MAX_LANES];
    ds4_session_snapshot base[TEST_METAL_BATCH_MAX_LANES];
    ds4_session_snapshot before[TEST_METAL_BATCH_MAX_LANES];
    ds4_session_snapshot serial_after[TEST_METAL_BATCH_MAX_LANES];
    ds4_session_snapshot batch_after[TEST_METAL_BATCH_MAX_LANES];
    float *reference;
    int vocab;
    uint64_t compared_logits;
} test_metal_batch_fixture;

static bool test_metal_batch_restore(
        ds4_session *session,
        const ds4_session_snapshot *snapshot,
        const char *where) {
    char err[160] = {0};
    if (ds4_session_load_snapshot(session, snapshot, err, sizeof(err)) == 0) {
        return true;
    }
    fprintf(stderr, "ds4-test: Metal batch snapshot restore failed at %s: %s\n",
            where, err);
    TEST_ASSERT(false);
    return false;
}

/* Compare one changing active set from its current frontier.  The singleton
 * run advances the real sessions first, then snapshots restore that identical
 * frontier before the batched run.  This keeps the test to one set of eight
 * Metal graphs while checking the public session API and full vocabulary
 * logits after every step. */
static bool test_metal_batch_compare_step(
        test_metal_batch_fixture *f,
        const uint32_t *active,
        uint32_t n_active,
        const char *case_name,
        uint32_t step) {
    ds4_session *lanes[TEST_METAL_BATCH_MAX_LANES];
    int tokens[TEST_METAL_BATCH_MAX_LANES];
    char err[160] = {0};

    TEST_ASSERT(n_active >= 2 && n_active <= TEST_METAL_BATCH_MAX_LANES);
    if (n_active < 2 || n_active > TEST_METAL_BATCH_MAX_LANES) return false;
    for (uint32_t b = 0; b < n_active; b++) {
        TEST_ASSERT(active[b] < TEST_METAL_BATCH_MAX_LANES);
        if (active[b] >= TEST_METAL_BATCH_MAX_LANES) return false;
        lanes[b] = f->session[active[b]];
        tokens[b] = ds4_session_argmax(lanes[b]);
        if (ds4_session_save_snapshot(lanes[b], &f->before[b], err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: Metal batch snapshot save failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            return false;
        }
    }

    for (uint32_t b = 0; b < n_active; b++) {
        if (ds4_session_eval(lanes[b], tokens[b], err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: singleton eval failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            return false;
        }
    }
    for (uint32_t b = 0; b < n_active; b++) {
        float *dst = f->reference + (uint64_t)b * (uint32_t)f->vocab;
        TEST_ASSERT(ds4_session_copy_logits(lanes[b], dst, f->vocab) == f->vocab);
        if (ds4_session_save_snapshot(lanes[b], &f->serial_after[b],
                                      err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: singleton post-step snapshot failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            return false;
        }
        if (!test_metal_batch_restore(lanes[b], &f->before[b], case_name)) return false;
    }

    if (ds4_session_eval_batch(lanes, tokens, n_active, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4-test: batch eval failed case=%s step=%u B=%u: %s\n",
                case_name, step, n_active, err);
        TEST_ASSERT(false);
        return false;
    }

    float *got = malloc((size_t)f->vocab * sizeof(*got));
    TEST_ASSERT(got != NULL);
    if (!got) return false;
    bool ok = true;
    for (uint32_t b = 0; b < n_active; b++) {
        const float *want = f->reference + (uint64_t)b * (uint32_t)f->vocab;
        if (ds4_session_copy_logits(lanes[b], got, f->vocab) != f->vocab) {
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        if (memcmp(got, want, (size_t)f->vocab * sizeof(*got)) != 0) {
            int at = 0;
            while (at < f->vocab &&
                   memcmp(&got[at], &want[at], sizeof(got[at])) == 0) at++;
            uint32_t got_bits = 0, want_bits = 0;
            if (at < f->vocab) {
                memcpy(&got_bits, &got[at], sizeof(got_bits));
                memcpy(&want_bits, &want[at], sizeof(want_bits));
            }
            fprintf(stderr,
                    "ds4-test: Metal batch logits mismatch case=%s step=%u B=%u lane=%u session=%u elem=%d got=0x%08x want=0x%08x\n",
                    case_name, step, n_active, b, active[b], at,
                    got_bits, want_bits);
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        if (ds4_session_save_snapshot(lanes[b], &f->batch_after[b],
                                      err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: batch post-step snapshot failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        const ds4_session_snapshot *serial = &f->serial_after[b];
        const ds4_session_snapshot *batch = &f->batch_after[b];
        if (serial->len != batch->len ||
            memcmp(serial->ptr, batch->ptr, (size_t)serial->len) != 0) {
            uint64_t at = 0;
            const uint64_t common = serial->len < batch->len ? serial->len : batch->len;
            while (at < common && serial->ptr[at] == batch->ptr[at]) at++;
            fprintf(stderr,
                    "ds4-test: Metal batch state mismatch case=%s step=%u B=%u lane=%u session=%u byte=%llu serial_len=%llu batch_len=%llu\n",
                    case_name, step, n_active, b, active[b],
                    (unsigned long long)at,
                    (unsigned long long)serial->len,
                    (unsigned long long)batch->len);
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        f->compared_logits += (uint64_t)f->vocab;
    }
    free(got);
    return ok;
}

/* Input rejection must occur before any lane advances.  Full-context setup
 * would require another complete Metal graph/prefill, so the focused referee
 * covers the practical zero-work failures here and leaves capacity exhaustion
 * to the API validation unit layer. */
static bool test_metal_batch_preflight_rejections(test_metal_batch_fixture *f) {
    char err[160] = {0};
    ds4_batch_lane_status st[2];
    int token0 = ds4_session_argmax(f->session[0]);
    int token1 = ds4_session_argmax(f->session[1]);

    ds4_session *duplicate[2] = {f->session[0], f->session[0]};
    int duplicate_tokens[2] = {token0, token0};
    const int duplicate_pos = ds4_session_pos(f->session[0]);
    TEST_ASSERT(ds4_session_eval_batch_status(duplicate, duplicate_tokens, 2,
                                              st, err, sizeof(err)) != 0);
    TEST_ASSERT(ds4_session_pos(f->session[0]) == duplicate_pos);
    TEST_ASSERT(st[0] == DS4_BATCH_LANE_UNTOUCHED);
    TEST_ASSERT(st[1] == DS4_BATCH_LANE_REJECTED);

    ds4_session_invalidate(f->session[0]);
    ds4_session *invalid[2] = {f->session[0], f->session[1]};
    int invalid_tokens[2] = {token0, token1};
    const int invalid_pos0 = ds4_session_pos(f->session[0]);
    const int invalid_pos1 = ds4_session_pos(f->session[1]);
    err[0] = '\0';
    TEST_ASSERT(ds4_session_eval_batch_status(invalid, invalid_tokens, 2,
                                              st, err, sizeof(err)) != 0);
    TEST_ASSERT(ds4_session_pos(f->session[0]) == invalid_pos0);
    TEST_ASSERT(ds4_session_pos(f->session[1]) == invalid_pos1);
    TEST_ASSERT(st[0] == DS4_BATCH_LANE_REJECTED);
    TEST_ASSERT(st[1] == DS4_BATCH_LANE_UNTOUCHED);

    return test_metal_batch_restore(f->session[0], &f->base[0],
                                    "invalid preflight reset") &&
           test_metal_batch_restore(f->session[1], &f->base[1],
                                    "invalid preflight peer reset");
}

static double test_metal_batch_timing_median(const double *values, uint32_t n) {
    double sorted[12];
    TEST_ASSERT(n > 0 && n <= 12);
    if (n == 0 || n > 12) return 0.0;
    memcpy(sorted, values, (size_t)n * sizeof(*sorted));
    for (uint32_t i = 1; i < n; i++) {
        const double v = sorted[i];
        uint32_t j = i;
        while (j > 0 && sorted[j - 1] > v) {
            sorted[j] = sorted[j - 1];
            j--;
        }
        sorted[j] = v;
    }
    return n & 1u ? sorted[n / 2u] :
        (sorted[n / 2u - 1u] + sorted[n / 2u]) * 0.5;
}

static double test_metal_batch_timing_total(const double *values, uint32_t n) {
    double total = 0.0;
    for (uint32_t i = 0; i < n; i++) total += values[i];
    return total;
}

static bool test_metal_batch_timing_trial(
        test_metal_batch_fixture *f,
        ds4_session **lanes,
        const int *tokens,
        uint32_t n_lanes,
        bool batch,
        double *elapsed) {
    char err[160] = {0};
    for (uint32_t b = 0; b < n_lanes; b++) {
        if (!test_metal_batch_restore(lanes[b], &f->base[b],
                                      "interleaved timing reset")) {
            return false;
        }
    }
    const double t0 = now_sec();
    if (batch) {
        if (ds4_session_eval_batch(lanes, tokens, n_lanes,
                                   err, sizeof(err)) != 0) {
            fprintf(stderr, "ds4-test: Metal batch timing eval failed: %s\n", err);
            TEST_ASSERT(false);
            return false;
        }
    } else {
        for (uint32_t b = 0; b < n_lanes; b++) {
            if (ds4_session_eval(lanes[b], tokens[b], err, sizeof(err)) != 0) {
                fprintf(stderr,
                        "ds4-test: Metal singleton timing eval failed lane=%u: %s\n",
                        b, err);
                TEST_ASSERT(false);
                return false;
            }
        }
    }
    *elapsed = now_sec() - t0;
    return true;
}

static bool test_metal_session_batch_interleaved_timing(
        test_metal_batch_fixture *f) {
    ds4_session *lanes[TEST_METAL_BATCH_MAX_LANES];
    int tokens[TEST_METAL_BATCH_MAX_LANES];
    for (uint32_t b = 0; b < TEST_METAL_BATCH_MAX_LANES; b++) {
        lanes[b] = f->session[b];
        if (!test_metal_batch_restore(lanes[b], &f->base[b],
                                      "timing token reset")) return false;
        tokens[b] = ds4_session_argmax(lanes[b]);
    }

    /* Untimed A and B fault weights, compile pipelines and establish the
     * identical snapshot/token work used by every measured trial. */
    double ignored = 0.0;
    if (!test_metal_batch_timing_trial(
            f, lanes, tokens, TEST_METAL_BATCH_MAX_LANES, false, &ignored) ||
        !test_metal_batch_timing_trial(
            f, lanes, tokens, TEST_METAL_BATCH_MAX_LANES, true, &ignored)) {
        return false;
    }

    double a[6] = {0}, b[6] = {0};
    double a_order[2][3] = {{0}}, b_order[2][3] = {{0}};
    uint32_t na = 0, nb = 0;
    uint32_t na_order[2] = {0}, nb_order[2] = {0};
    for (uint32_t block = 0; block < 2; block++) {
        /* block 0: ABABAB; block 1: BABABA. */
        for (uint32_t trial = 0; trial < 6; trial++) {
            const bool batch = ((trial + block) & 1u) != 0;
            double elapsed = 0.0;
            if (!test_metal_batch_timing_trial(
                    f, lanes, tokens, TEST_METAL_BATCH_MAX_LANES,
                    batch, &elapsed)) return false;
            if (batch) {
                b[nb++] = elapsed;
                b_order[block][nb_order[block]++] = elapsed;
            } else {
                a[na++] = elapsed;
                a_order[block][na_order[block]++] = elapsed;
            }
        }
    }

    const double a_total = test_metal_batch_timing_total(a, na);
    const double b_total = test_metal_batch_timing_total(b, nb);
    fprintf(stderr,
            "ds4-test: Metal session batch timing B=8 fixed-work "
            "A(singleton-set) total=%.3fs median=%.3fs "
            "ABABAB(total=%.3fs median=%.3fs) BABABA(total=%.3fs median=%.3fs); "
            "B(batch-set) total=%.3fs median=%.3fs "
            "ABABAB(total=%.3fs median=%.3fs) BABABA(total=%.3fs median=%.3fs); "
            "total_speedup=%.2fx\n",
            a_total, test_metal_batch_timing_median(a, na),
            test_metal_batch_timing_total(a_order[0], na_order[0]),
            test_metal_batch_timing_median(a_order[0], na_order[0]),
            test_metal_batch_timing_total(a_order[1], na_order[1]),
            test_metal_batch_timing_median(a_order[1], na_order[1]),
            b_total, test_metal_batch_timing_median(b, nb),
            test_metal_batch_timing_total(b_order[0], nb_order[0]),
            test_metal_batch_timing_median(b_order[0], nb_order[0]),
            test_metal_batch_timing_total(b_order[1], nb_order[1]),
            test_metal_batch_timing_median(b_order[1], nb_order[1]),
            b_total > 0.0 ? a_total / b_total : 0.0);
    return true;
}

static bool test_metal_shared_gate_up_timing_trial(
        test_metal_batch_fixture *f,
        ds4_session **lanes,
        const int *tokens,
        bool fused,
        double *elapsed) {
    const char *disable = "DS4_METAL_DISABLE_SHARED_GATE_UP_DECODE_BATCH_FUSION";
    if (fused) unsetenv(disable);
    else setenv(disable, "1", 1);

    for (uint32_t b = 0; b < TEST_METAL_BATCH_MAX_LANES; b++) {
        if (!test_metal_batch_restore(lanes[b], &f->base[b],
                                      "shared gate/up timing reset")) {
            return false;
        }
    }
    char err[160] = {0};
    const double t0 = now_sec();
    if (ds4_session_eval_batch(lanes, tokens,
                               TEST_METAL_BATCH_MAX_LANES,
                               err, sizeof(err)) != 0) {
        fprintf(stderr,
                "ds4-test: shared gate/up %s batch timing eval failed: %s\n",
                fused ? "fused" : "decomposed", err);
        TEST_ASSERT(false);
        return false;
    }
    *elapsed = now_sec() - t0;
    return true;
}

static bool test_metal_shared_gate_up_interleaved_timing(
        test_metal_batch_fixture *f) {
    const char *disable = "DS4_METAL_DISABLE_SHARED_GATE_UP_DECODE_BATCH_FUSION";
    char *saved_disable = test_save_env(disable);
    ds4_session *lanes[TEST_METAL_BATCH_MAX_LANES];
    int tokens[TEST_METAL_BATCH_MAX_LANES];
    bool ok = true;
    for (uint32_t b = 0; b < TEST_METAL_BATCH_MAX_LANES; b++) {
        lanes[b] = f->session[b];
        if (!test_metal_batch_restore(lanes[b], &f->base[b],
                                      "shared gate/up timing token reset")) {
            ok = false;
            goto done;
        }
        tokens[b] = ds4_session_argmax(lanes[b]);
    }

    /* Untimed full-eval warmups fault/compile both integration paths. */
    double ignored = 0.0;
    if (!test_metal_shared_gate_up_timing_trial(
            f, lanes, tokens, true, &ignored) ||
        !test_metal_shared_gate_up_timing_trial(
            f, lanes, tokens, false, &ignored)) {
        ok = false;
        goto done;
    }

    double fused[6] = {0}, decomposed[6] = {0};
    double fused_order[2][3] = {{0}}, decomposed_order[2][3] = {{0}};
    uint32_t nf = 0, nd = 0;
    uint32_t nf_order[2] = {0}, nd_order[2] = {0};
    for (uint32_t block = 0; block < 2; block++) {
        /* block 0: FDFDFD; block 1: DFDFDF. */
        for (uint32_t trial = 0; trial < 6; trial++) {
            const bool use_fused = ((trial + block) & 1u) == 0;
            double elapsed = 0.0;
            if (!test_metal_shared_gate_up_timing_trial(
                    f, lanes, tokens, use_fused, &elapsed)) {
                ok = false;
                goto done;
            }
            if (use_fused) {
                fused[nf++] = elapsed;
                fused_order[block][nf_order[block]++] = elapsed;
            } else {
                decomposed[nd++] = elapsed;
                decomposed_order[block][nd_order[block]++] = elapsed;
            }
        }
    }

    const double fused_total = test_metal_batch_timing_total(fused, nf);
    const double decomposed_total =
        test_metal_batch_timing_total(decomposed, nd);
    fprintf(stderr,
            "ds4-test: Metal shared gate/up full-batch timing B=8 fixed-work "
            "F(fused) total=%.3fs median=%.3fs "
            "FDFDFD(total=%.3fs median=%.3fs) DFDFDF(total=%.3fs median=%.3fs); "
            "D(decomposed) total=%.3fs median=%.3fs "
            "FDFDFD(total=%.3fs median=%.3fs) DFDFDF(total=%.3fs median=%.3fs); "
            "fused_speedup=%.2fx\n",
            fused_total, test_metal_batch_timing_median(fused, nf),
            test_metal_batch_timing_total(fused_order[0], nf_order[0]),
            test_metal_batch_timing_median(fused_order[0], nf_order[0]),
            test_metal_batch_timing_total(fused_order[1], nf_order[1]),
            test_metal_batch_timing_median(fused_order[1], nf_order[1]),
            decomposed_total,
            test_metal_batch_timing_median(decomposed, nd),
            test_metal_batch_timing_total(
                decomposed_order[0], nd_order[0]),
            test_metal_batch_timing_median(
                decomposed_order[0], nd_order[0]),
            test_metal_batch_timing_total(
                decomposed_order[1], nd_order[1]),
            test_metal_batch_timing_median(
                decomposed_order[1], nd_order[1]),
            fused_total > 0.0 ? decomposed_total / fused_total : 0.0);

done:
    test_restore_env(disable, saved_disable);
    return ok;
}

static void test_metal_session_batch_referee_impl(
        bool run_timing, bool run_shared_gate_up_timing) {
    ds4_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (ds4_engine_has_mtp(engine) || test_env_bool("DS4_TEST_SSD_STREAMING")) {
        fprintf(stderr,
                "ds4-test: metal-session-batch skipped (requires non-streaming Metal with MTP disabled)\n");
        return;
    }

    test_metal_batch_fixture f = {0};
    f.vocab = ds4_engine_vocab_size(engine);
    TEST_ASSERT(f.vocab > 0);
    if (f.vocab <= 0) return;
    f.reference = malloc((size_t)TEST_METAL_BATCH_MAX_LANES *
                         (size_t)f.vocab * sizeof(*f.reference));
    TEST_ASSERT(f.reference != NULL);
    if (!f.reference) return;

    static const char *subjects[TEST_METAL_BATCH_MAX_LANES] = {
        "amber", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor",
    };
    char err[160] = {0};
    bool ready = true;
    for (uint32_t i = 0; i < TEST_METAL_BATCH_MAX_LANES && ready; i++) {
        TEST_ASSERT(ds4_session_create(&f.session[i], engine, 256) == 0);
        if (!f.session[i]) { ready = false; break; }

        char prompt_text[512];
        int used = snprintf(prompt_text, sizeof(prompt_text),
                            "Return the word %s and then its index %u. Context markers:",
                            subjects[i], i);
        for (uint32_t r = 0; r <= i && used > 0 && used < (int)sizeof(prompt_text); r++) {
            used += snprintf(prompt_text + used, sizeof(prompt_text) - (size_t)used,
                             " %s-%u", subjects[i], r);
        }
        ds4_tokens prompt = {0};
        ds4_encode_chat_prompt(engine, "", prompt_text, DS4_THINK_NONE, &prompt);
        TEST_ASSERT(prompt.len > 0 && prompt.len < 240);
        if (prompt.len <= 0 || prompt.len >= 240 ||
            ds4_session_sync(f.session[i], &prompt, err, sizeof(err)) != 0 ||
            ds4_session_save_snapshot(f.session[i], &f.base[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "ds4-test: Metal batch fixture lane %u failed: %s\n", i, err);
            TEST_ASSERT(false);
            ready = false;
        }
        if (i > 0) TEST_ASSERT(ds4_session_pos(f.session[i]) != ds4_session_pos(f.session[i - 1]));
        ds4_tokens_free(&prompt);
    }

    if (ready) ready = test_metal_batch_preflight_rejections(&f);

    /* Untimed correctness warmup faults model pages and compiles/executes both
     * paths.  Performance measurement, when explicitly selected, is a later
     * phase and never reuses these correctness timings. */
    if (ready) {
        uint32_t warm[TEST_METAL_BATCH_MAX_LANES];
        for (uint32_t i = 0; i < TEST_METAL_BATCH_MAX_LANES; i++) warm[i] = i;
        ready = test_metal_batch_compare_step(&f, warm,
                                               TEST_METAL_BATCH_MAX_LANES,
                                               "untimed warmup", 0);
        f.compared_logits = 0;
    }

    /* Every B, with a deterministic reorder and two autoregressive steps.
     * Positions/KV differ across lanes, and reordered session pointers prove
     * batch rows are not accidentally tied to allocation order. */
    for (uint32_t B = 2; ready && B <= TEST_METAL_BATCH_MAX_LANES; B++) {
        uint32_t active[TEST_METAL_BATCH_MAX_LANES];
        for (uint32_t i = 0; i < TEST_METAL_BATCH_MAX_LANES; i++) {
            if (!test_metal_batch_restore(f.session[i], &f.base[i], "B reset")) {
                ready = false;
                break;
            }
        }
        for (uint32_t b = 0; b < B; b++) active[b] = (B - 1u - b) * 3u % B;
        /* Multiplication by three is not a permutation when B is divisible by
         * three; repair duplicates with a simple reverse order in those cases. */
        if (B % 3u == 0) for (uint32_t b = 0; b < B; b++) active[b] = B - 1u - b;
        for (uint32_t step = 0; ready && step < 2; step++) {
            ready = test_metal_batch_compare_step(&f, active, B, "reordered", step);
        }
    }

    /* Duplicate content cannot use duplicate session pointers (the API
     * correctly rejects those), so restore the same lane-0 snapshot into
     * distinct graphs.  B=2 covers the minimum and B=8 maximal collision. */
    const uint32_t duplicate_sizes[] = {2, 8};
    for (uint32_t ci = 0; ready && ci < 2; ci++) {
        const uint32_t B = duplicate_sizes[ci];
        uint32_t active[TEST_METAL_BATCH_MAX_LANES];
        for (uint32_t b = 0; b < B; b++) {
            active[b] = b;
            ready = test_metal_batch_restore(f.session[b], &f.base[0], "duplicate reset");
            if (!ready) break;
        }
        if (ready) ready = test_metal_batch_compare_step(&f, active, B, "duplicate", 0);
    }

    /* Mid-flight churn: stable session identities join, reorder and retire.
     * A retired lane is left untouched; a joining lane starts from its own
     * distinct prefilled frontier. */
    static const uint32_t churn[][TEST_METAL_BATCH_MAX_LANES] = {
        {0, 1},
        {0, 1, 2, 3},
        {3, 0, 2, 4},
        {4, 7, 3, 5, 6},
        {6, 4, 5},
    };
    static const uint32_t churn_n[] = {2, 4, 4, 5, 3};
    for (uint32_t i = 0; ready && i < TEST_METAL_BATCH_MAX_LANES; i++) {
        ready = test_metal_batch_restore(f.session[i], &f.base[i], "churn reset");
    }
    for (uint32_t step = 0; ready && step < sizeof(churn_n) / sizeof(churn_n[0]); step++) {
        ready = test_metal_batch_compare_step(&f, churn[step], churn_n[step],
                                              "churn", step);
    }

    if (ready) {
        fprintf(stderr,
                "ds4-test: Metal session batch referee compared=%llu logits\n",
                (unsigned long long)f.compared_logits);
    }
    if (ready && run_timing) {
        ready = test_metal_session_batch_interleaved_timing(&f);
    }
    if (ready && run_shared_gate_up_timing) {
        ready = test_metal_shared_gate_up_interleaved_timing(&f);
    }

    for (uint32_t i = 0; i < TEST_METAL_BATCH_MAX_LANES; i++) {
        ds4_session_snapshot_free(&f.batch_after[i]);
        ds4_session_snapshot_free(&f.serial_after[i]);
        ds4_session_snapshot_free(&f.before[i]);
        ds4_session_snapshot_free(&f.base[i]);
        ds4_session_free(f.session[i]);
    }
    free(f.reference);
}

static void test_metal_session_batch_referee(void) {
    test_metal_session_batch_referee_impl(false, false);
}

static void test_metal_session_batch_timing(void) {
    test_metal_session_batch_referee_impl(true, false);
}

static void test_metal_shared_gate_up_batch_timing(void) {
    test_metal_session_batch_referee_impl(false, true);
}

/* Long-context sibling of test_metal_batch_compare_step.  Execute the shared
 * batch first, then restore and referee each lane serially.  This keeps only
 * one batch and one serial post-step snapshot live at a time; at a 4K frontier
 * those payloads are large enough that retaining three snapshots per lane is
 * needlessly expensive.  When common_before is non-NULL every active lane is
 * reset to that shared frontier, otherwise the current per-lane frontiers are
 * captured for a mid-flight churn step. */
static bool test_metal_batch_compare_step_compact(
        test_metal_batch_fixture *f,
        const uint32_t *active,
        uint32_t n_active,
        const ds4_session_snapshot *common_before,
        const char *case_name,
        uint32_t step) {
    ds4_session *lanes[TEST_METAL_BATCH_MAX_LANES] = {0};
    ds4_session_snapshot before[TEST_METAL_BATCH_MAX_LANES] = {0};
    ds4_session_snapshot batch_after = {0};
    ds4_session_snapshot serial_after = {0};
    int tokens[TEST_METAL_BATCH_MAX_LANES] = {0};
    char err[160] = {0};
    bool ok = true;

    TEST_ASSERT(n_active >= 2 && n_active <= TEST_METAL_BATCH_MAX_LANES);
    if (n_active < 2 || n_active > TEST_METAL_BATCH_MAX_LANES) return false;
    for (uint32_t b = 0; b < n_active; b++) {
        TEST_ASSERT(active[b] < TEST_METAL_BATCH_MAX_LANES);
        if (active[b] >= TEST_METAL_BATCH_MAX_LANES) {
            ok = false;
            goto done;
        }
        lanes[b] = f->session[active[b]];
        if (common_before) {
            if (!test_metal_batch_restore(lanes[b], common_before, case_name)) {
                ok = false;
                goto done;
            }
        } else if (ds4_session_save_snapshot(lanes[b], &before[b],
                                             err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: Metal 4K batch pre-step snapshot failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            ok = false;
            goto done;
        }
        tokens[b] = ds4_session_argmax(lanes[b]);
    }

    if (ds4_session_eval_batch(lanes, tokens, n_active, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4-test: Metal 4K batch eval failed case=%s step=%u B=%u: %s\n",
                case_name, step, n_active, err);
        TEST_ASSERT(false);
        ok = false;
        goto done;
    }

    float *serial_logits = malloc((size_t)f->vocab * sizeof(*serial_logits));
    TEST_ASSERT(serial_logits != NULL);
    if (!serial_logits) {
        ok = false;
        goto done;
    }
    for (uint32_t b = 0; b < n_active; b++) {
        float *batch_logits = f->reference + (uint64_t)b * (uint32_t)f->vocab;
        TEST_ASSERT(ds4_session_copy_logits(lanes[b], batch_logits, f->vocab) == f->vocab);
        if (ds4_session_save_snapshot(lanes[b], &batch_after,
                                      err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: Metal 4K batch post-step snapshot failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            ok = false;
            break;
        }

        const ds4_session_snapshot *restore = common_before ? common_before : &before[b];
        if (!test_metal_batch_restore(lanes[b], restore, case_name)) {
            ok = false;
            break;
        }
        if (ds4_session_eval(lanes[b], tokens[b], err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: Metal 4K singleton eval failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        TEST_ASSERT(ds4_session_copy_logits(lanes[b], serial_logits, f->vocab) == f->vocab);
        if (memcmp(serial_logits, batch_logits,
                   (size_t)f->vocab * sizeof(*serial_logits)) != 0) {
            int at = 0;
            while (at < f->vocab &&
                   memcmp(&serial_logits[at], &batch_logits[at],
                          sizeof(serial_logits[at])) == 0) at++;
            uint32_t serial_bits = 0, batch_bits = 0;
            if (at < f->vocab) {
                memcpy(&serial_bits, &serial_logits[at], sizeof(serial_bits));
                memcpy(&batch_bits, &batch_logits[at], sizeof(batch_bits));
            }
            fprintf(stderr,
                    "ds4-test: Metal 4K batch logits mismatch case=%s step=%u B=%u lane=%u session=%u elem=%d serial=0x%08x batch=0x%08x\n",
                    case_name, step, n_active, b, active[b], at,
                    serial_bits, batch_bits);
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        if (ds4_session_save_snapshot(lanes[b], &serial_after,
                                      err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: Metal 4K singleton post-step snapshot failed case=%s step=%u lane=%u: %s\n",
                    case_name, step, b, err);
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        if (serial_after.len != batch_after.len ||
            memcmp(serial_after.ptr, batch_after.ptr,
                   (size_t)serial_after.len) != 0) {
            uint64_t at = 0;
            const uint64_t common = serial_after.len < batch_after.len
                ? serial_after.len : batch_after.len;
            while (at < common && serial_after.ptr[at] == batch_after.ptr[at]) at++;
            fprintf(stderr,
                    "ds4-test: Metal 4K batch state mismatch case=%s step=%u B=%u lane=%u session=%u byte=%llu serial_len=%llu batch_len=%llu\n",
                    case_name, step, n_active, b, active[b],
                    (unsigned long long)at,
                    (unsigned long long)serial_after.len,
                    (unsigned long long)batch_after.len);
            TEST_ASSERT(false);
            ok = false;
            break;
        }
        f->compared_logits += (uint64_t)f->vocab;
    }
    free(serial_logits);

done:
    for (uint32_t b = 0; b < n_active; b++) {
        ds4_session_snapshot_free(&before[b]);
    }
    ds4_session_snapshot_free(&batch_after);
    ds4_session_snapshot_free(&serial_after);
    return ok;
}

static void test_metal_session_batch_4k_referee(void) {
    enum {
        /* Decode switches from dense compressed attention to indexer score +
         * fixed top-k once a ratio-4 layer has more than 1024 compressed rows.
         * 4112 / 4 = 1028, so the very next token is unambiguously on that path. */
        TEST_METAL_BATCH_4K_TOKENS = 4112,
        TEST_METAL_BATCH_4K_CTX = 4352,
        TEST_METAL_BATCH_INDEXER_THRESHOLD = 1024,
        TEST_METAL_BATCH_INDEXER_MAX_TOP_K = 1024,
    };

    const char *sparse_threshold_env =
        getenv("DS4_METAL_DECODE_INDEXER_SPARSE_THRESHOLD");
    if (sparse_threshold_env && sparse_threshold_env[0] &&
        strcmp(sparse_threshold_env, "1024") != 0) {
        fprintf(stderr,
                "ds4-test: metal-session-batch-4k skipped "
                "(requires default/1024 decode indexer sparse threshold, got %s)\n",
                sparse_threshold_env);
        return;
    }

    ds4_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (!ds4_engine_decode_batch_supported(engine)) {
        fprintf(stderr,
                "ds4-test: metal-session-batch-4k skipped (requires supported non-streaming Metal batch engine with MTP disabled)\n");
        return;
    }

    uint32_t ratio4_layer = UINT32_MAX;
    const int n_layer = ds4_engine_layer_count(engine);
    for (int il = 0; il < n_layer; il++) {
        if (ds4_engine_layer_compress_ratio(engine, (uint32_t)il) == 4) {
            ratio4_layer = (uint32_t)il;
            break;
        }
    }
    if (ratio4_layer == UINT32_MAX) {
        fprintf(stderr,
                "ds4-test: metal-session-batch-4k skipped (model has no ratio-4 indexed-attention layer)\n");
        return;
    }

    test_metal_batch_fixture f = {0};
    ds4_tokens seed = {0};
    ds4_tokens prompt = {0};
    f.vocab = ds4_engine_vocab_size(engine);
    TEST_ASSERT(f.vocab > 0);
    if (f.vocab <= 0) goto cleanup;
    f.reference = malloc((size_t)TEST_METAL_BATCH_MAX_LANES *
                         (size_t)f.vocab * sizeof(*f.reference));
    TEST_ASSERT(f.reference != NULL);
    if (!f.reference) goto cleanup;

    char err[160] = {0};
    bool ready = ds4_session_create(&f.session[0], engine,
                                    TEST_METAL_BATCH_4K_CTX) == 0;
    TEST_ASSERT(ready && f.session[0] != NULL);
    if (ready) {
        ds4_tokenize_text(engine,
                          " indexer referee alpha beta gamma delta epsilon",
                          &seed);
        TEST_ASSERT(seed.len > 0);
        ready = seed.len > 0;
    }
    for (int i = 0; ready && i < TEST_METAL_BATCH_4K_TOKENS; i++) {
        ds4_tokens_push(&prompt, seed.v[i % seed.len]);
    }

    const double prefill_t0 = now_sec();
    if (ready && (ds4_session_sync(f.session[0], &prompt,
                                   err, sizeof(err)) != 0 ||
                  ds4_session_save_snapshot(f.session[0], &f.base[0],
                                            err, sizeof(err)) != 0)) {
        fprintf(stderr, "ds4-test: Metal 4K base fixture failed: %s\n", err);
        TEST_ASSERT(false);
        ready = false;
    }
    const double prefill_sec = now_sec() - prefill_t0;
    if (ready) {
        const int pos = ds4_session_pos(f.session[0]);
        const uint32_t ratio =
            ds4_engine_layer_compress_ratio(engine, ratio4_layer);
        TEST_ASSERT(pos == TEST_METAL_BATCH_4K_TOKENS);
        TEST_ASSERT(ratio == 4);
        /* Public position and model compression metadata prove this fixture has
         * 1028 completed compressed rows.  That exceeds both the required
         * 1024-row sparse threshold and the largest configured top-k among the
         * supported shapes (1024), rather than merely testing another long
         * dense-attention token. */
        const uint32_t compressed_rows = (uint32_t)pos / ratio;
        TEST_ASSERT(compressed_rows > TEST_METAL_BATCH_INDEXER_THRESHOLD);
        TEST_ASSERT(compressed_rows > TEST_METAL_BATCH_INDEXER_MAX_TOP_K);
        fprintf(stderr,
                "ds4-test: Metal 4K fixture pos=%d ratio4_layer=%u compressed_rows=%u snapshot=%.1f MiB prefill=%.3fs\n",
                pos, ratio4_layer, compressed_rows,
                (double)f.base[0].len / (1024.0 * 1024.0), prefill_sec);
    }

    /* Prefill exactly once.  Every other graph starts by restoring the same
     * serialized 4112-token frontier, avoiding seven redundant long prefills. */
    for (uint32_t i = 1; ready && i < TEST_METAL_BATCH_MAX_LANES; i++) {
        if (ds4_session_create(&f.session[i], engine,
                               TEST_METAL_BATCH_4K_CTX) != 0 ||
            !f.session[i] ||
            !test_metal_batch_restore(f.session[i], &f.base[0],
                                      "4K clone")) {
            TEST_ASSERT(false);
            ready = false;
        }
        if (ready) TEST_ASSERT(ds4_session_pos(f.session[i]) == TEST_METAL_BATCH_4K_TOKENS);
    }

    /* One exact state/logit comparison for every supported batch width.  The
     * reverse order catches accidental coupling between batch row and session
     * allocation order without doubling the expensive long-context workload. */
    for (uint32_t B = 2; ready && B <= TEST_METAL_BATCH_MAX_LANES; B++) {
        uint32_t active[TEST_METAL_BATCH_MAX_LANES];
        for (uint32_t b = 0; b < B; b++) active[b] = B - 1u - b;
        ready = test_metal_batch_compare_step_compact(
            &f, active, B, &f.base[0], "4K reordered", B);
    }

    /* A small genuine mid-flight churn: lanes 0/1 advance, two lanes join at
     * the next step in a different order, then one retires while lane 4 joins.
     * The compact referee snapshots each current frontier before the shared
     * eval, so joining/reordering cannot silently reset established lanes. */
    static const uint32_t churn[][TEST_METAL_BATCH_MAX_LANES] = {
        {0, 1},
        {1, 3, 0, 2},
        {3, 1, 4},
    };
    static const uint32_t churn_n[] = {2, 4, 3};
    for (uint32_t i = 0; ready && i < TEST_METAL_BATCH_MAX_LANES; i++) {
        ready = test_metal_batch_restore(f.session[i], &f.base[0],
                                         "4K churn reset");
    }
    for (uint32_t step = 0; ready && step < sizeof(churn_n) / sizeof(churn_n[0]); step++) {
        ready = test_metal_batch_compare_step_compact(
            &f, churn[step], churn_n[step], NULL, "4K churn", step);
    }

    if (ready) {
        fprintf(stderr,
                "ds4-test: Metal 4K session batch referee compared=%llu logits\n",
                (unsigned long long)f.compared_logits);
    }

    ds4_tokens_free(&prompt);
    ds4_tokens_free(&seed);
cleanup:
    for (uint32_t i = 0; i < TEST_METAL_BATCH_MAX_LANES; i++) {
        ds4_session_free(f.session[i]);
    }
    ds4_session_snapshot_free(&f.base[0]);
    free(f.reference);
}

/* Lane-local failure recovery referee (DS4_TEST_DECODE_BATCH_FAIL injection).
 *
 * Proves the blast-radius contract of ds4_session_eval_batch_status(): an
 * injected failure attributed to lane k errors ONLY lane k, and every other
 * lane's logits and state stay BITWISE identical to a run without the
 * injection.  The recovery emulated here is exactly the server worker-loop
 * policy: FAILED lanes error, everything else falls back to a singleton eval
 * of the already-sampled pending token, and the culprit retires while the
 * survivors keep batching. */
#define TEST_FAULT_LANES 4u
#define TEST_FAULT_STEPS 4u
#define TEST_FAULT_FAIL_STEP 2u   /* 0-based reference step of the injection */
#define TEST_FAULT_FAIL_LANE 1u   /* batch-relative culprit lane */

static void test_metal_session_batch_fault_referee(void) {
    ds4_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (!ds4_engine_decode_batch_supported(engine)) {
        fprintf(stderr,
                "ds4-test: metal-session-batch-fault skipped (requires supported non-streaming Metal batch engine with MTP disabled)\n");
        return;
    }
    unsetenv("DS4_TEST_DECODE_BATCH_FAIL");

    const int vocab = ds4_engine_vocab_size(engine);
    TEST_ASSERT(vocab > 0);
    if (vocab <= 0) return;

    ds4_session *session[TEST_FAULT_LANES] = {0};
    ds4_session_snapshot base[TEST_FAULT_LANES] = {0};
    int ref_tokens[TEST_FAULT_STEPS][TEST_FAULT_LANES];
    float *ref = malloc((size_t)TEST_FAULT_STEPS * TEST_FAULT_LANES *
                        (size_t)vocab * sizeof(*ref));
    float *got = malloc((size_t)vocab * sizeof(*got));
    TEST_ASSERT(ref != NULL && got != NULL);
    if (!ref || !got) goto cleanup;

    static const char *subjects[TEST_FAULT_LANES] = {
        "quartz", "raven", "sable", "tundra",
    };
    char err[160] = {0};
    bool ready = true;
    for (uint32_t i = 0; i < TEST_FAULT_LANES && ready; i++) {
        TEST_ASSERT(ds4_session_create(&session[i], engine, 256) == 0);
        if (!session[i]) { ready = false; break; }
        char prompt_text[512];
        int used = snprintf(prompt_text, sizeof(prompt_text),
                            "Return the word %s and then its index %u. Context markers:",
                            subjects[i], i);
        for (uint32_t r = 0; r <= i && used > 0 && used < (int)sizeof(prompt_text); r++) {
            used += snprintf(prompt_text + used, sizeof(prompt_text) - (size_t)used,
                             " %s-%u", subjects[i], r);
        }
        ds4_tokens prompt = {0};
        ds4_encode_chat_prompt(engine, "", prompt_text, DS4_THINK_NONE, &prompt);
        TEST_ASSERT(prompt.len > 0 && prompt.len < 240);
        if (prompt.len <= 0 || prompt.len >= 240 ||
            ds4_session_sync(session[i], &prompt, err, sizeof(err)) != 0 ||
            ds4_session_save_snapshot(session[i], &base[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "ds4-test: fault referee lane %u fixture failed: %s\n",
                    i, err);
            TEST_ASSERT(false);
            ready = false;
        }
        ds4_tokens_free(&prompt);
    }
    if (!ready) goto cleanup;

    /* Reference: TEST_FAULT_STEPS clean batched steps over all lanes,
     * recording each lane's argmax continuation and full logits. */
    for (uint32_t step = 0; ready && step < TEST_FAULT_STEPS; step++) {
        ds4_session *lanes[TEST_FAULT_LANES];
        int tokens[TEST_FAULT_LANES];
        ds4_batch_lane_status st[TEST_FAULT_LANES];
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            lanes[b] = session[b];
            tokens[b] = ds4_session_argmax(session[b]);
            ref_tokens[step][b] = tokens[b];
        }
        if (ds4_session_eval_batch_status(lanes, tokens, TEST_FAULT_LANES,
                                          st, err, sizeof(err)) != 0) {
            fprintf(stderr, "ds4-test: fault referee reference step %u failed: %s\n",
                    step, err);
            TEST_ASSERT(false);
            ready = false;
            break;
        }
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            TEST_ASSERT(st[b] == DS4_BATCH_LANE_OK);
            float *dst = ref + ((size_t)step * TEST_FAULT_LANES + b) * (size_t)vocab;
            TEST_ASSERT(ds4_session_copy_logits(session[b], dst, vocab) == vocab);
        }
    }
    if (!ready) goto cleanup;

    for (uint32_t i = 0; i < TEST_FAULT_LANES && ready; i++) {
        ready = test_metal_batch_restore(session[i], &base[i], "fault base reset");
    }
    if (!ready) goto cleanup;

    /* Injected run, "solo" mode: the third batched call while the variable is
     * set (== reference step TEST_FAULT_FAIL_STEP) rejects the culprit lane,
     * whose singleton fallback then also fails — the full real-failure chain.
     * Survivors must match the reference bitwise at every step, through the
     * fallback step and the shrunken batch afterwards. */
    TEST_ASSERT(setenv("DS4_TEST_DECODE_BATCH_FAIL", "1:3:solo", 1) == 0);
    {
        ds4_session *act[TEST_FAULT_LANES];
        uint32_t act_id[TEST_FAULT_LANES];
        uint32_t n_act = TEST_FAULT_LANES;
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            act[b] = session[b];
            act_id[b] = b;
        }
        for (uint32_t step = 0; ready && step < TEST_FAULT_STEPS; step++) {
            int tokens[TEST_FAULT_LANES];
            int pos_before[TEST_FAULT_LANES];
            ds4_batch_lane_status st[TEST_FAULT_LANES];
            for (uint32_t b = 0; b < n_act; b++) {
                tokens[b] = ds4_session_argmax(act[b]);
                TEST_ASSERT(tokens[b] == ref_tokens[step][act_id[b]]);
                pos_before[b] = ds4_session_pos(act[b]);
            }
            err[0] = '\0';
            const int rc = ds4_session_eval_batch_status(act, tokens, n_act,
                                                         st, err, sizeof(err));
            if (step == TEST_FAULT_FAIL_STEP) {
                TEST_ASSERT(rc != 0);
                for (uint32_t b = 0; b < n_act; b++) {
                    TEST_ASSERT(st[b] == (b == TEST_FAULT_FAIL_LANE ?
                                          DS4_BATCH_LANE_REJECTED :
                                          DS4_BATCH_LANE_UNTOUCHED));
                    TEST_ASSERT(ds4_session_pos(act[b]) == pos_before[b]);
                }
                /* Server-policy fallback: singleton eval for every
                 * non-FAILED lane; the culprit errors lane-locally. */
                for (uint32_t b = 0; ready && b < n_act; b++) {
                    err[0] = '\0';
                    const int src = ds4_session_eval(act[b], tokens[b],
                                                     err, sizeof(err));
                    if (b == TEST_FAULT_FAIL_LANE) {
                        TEST_ASSERT(src != 0);
                        TEST_ASSERT(ds4_session_pos(act[b]) == pos_before[b]);
                        continue;
                    }
                    TEST_ASSERT(src == 0);
                    if (src != 0) { ready = false; break; }
                    const float *want = ref +
                        ((size_t)step * TEST_FAULT_LANES + act_id[b]) * (size_t)vocab;
                    TEST_ASSERT(ds4_session_copy_logits(act[b], got, vocab) == vocab);
                    TEST_ASSERT(memcmp(got, want, (size_t)vocab * sizeof(*got)) == 0);
                }
                /* Retire the culprit, as the server does when the lane's
                 * request finalizes with an error. */
                for (uint32_t b = TEST_FAULT_FAIL_LANE; b + 1u < n_act; b++) {
                    act[b] = act[b + 1u];
                    act_id[b] = act_id[b + 1u];
                }
                n_act--;
            } else {
                if (rc != 0) {
                    fprintf(stderr,
                            "ds4-test: fault referee injected-run step %u failed: %s\n",
                            step, err);
                    TEST_ASSERT(false);
                    ready = false;
                    break;
                }
                for (uint32_t b = 0; b < n_act; b++) {
                    TEST_ASSERT(st[b] == DS4_BATCH_LANE_OK);
                    const float *want = ref +
                        ((size_t)step * TEST_FAULT_LANES + act_id[b]) * (size_t)vocab;
                    TEST_ASSERT(ds4_session_copy_logits(act[b], got, vocab) == vocab);
                    TEST_ASSERT(memcmp(got, want, (size_t)vocab * sizeof(*got)) == 0);
                }
            }
        }
        if (ready) {
            fprintf(stderr,
                    "ds4-test: fault referee: culprit lane isolated at step %u, "
                    "%u survivors bitwise-identical across %u steps\n",
                    TEST_FAULT_FAIL_STEP, n_act, TEST_FAULT_STEPS);
        }
    }
    unsetenv("DS4_TEST_DECODE_BATCH_FAIL");
    if (!ready) goto cleanup;

    /* "grow" mode: a pre-flight rejection is stateless for every lane, the
     * culprit included — after a spurious rejection all lanes recover through
     * the singleton path with reference-identical logits. */
    for (uint32_t i = 0; i < TEST_FAULT_LANES && ready; i++) {
        ready = test_metal_batch_restore(session[i], &base[i], "fault grow reset");
    }
    if (ready) {
        TEST_ASSERT(setenv("DS4_TEST_DECODE_BATCH_FAIL", "2:0:grow", 1) == 0);
        ds4_session *lanes[TEST_FAULT_LANES];
        int tokens[TEST_FAULT_LANES];
        int pos_before[TEST_FAULT_LANES];
        ds4_batch_lane_status st[TEST_FAULT_LANES];
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            lanes[b] = session[b];
            tokens[b] = ds4_session_argmax(session[b]);
            pos_before[b] = ds4_session_pos(session[b]);
        }
        err[0] = '\0';
        TEST_ASSERT(ds4_session_eval_batch_status(lanes, tokens, TEST_FAULT_LANES,
                                                  st, err, sizeof(err)) != 0);
        unsetenv("DS4_TEST_DECODE_BATCH_FAIL");
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            TEST_ASSERT(st[b] == (b == 2u ? DS4_BATCH_LANE_REJECTED :
                                            DS4_BATCH_LANE_UNTOUCHED));
            TEST_ASSERT(ds4_session_pos(session[b]) == pos_before[b]);
        }
        for (uint32_t b = 0; ready && b < TEST_FAULT_LANES; b++) {
            err[0] = '\0';
            TEST_ASSERT(ds4_session_eval(session[b], tokens[b],
                                         err, sizeof(err)) == 0);
            const float *want = ref + (size_t)b * (size_t)vocab;  /* step 0 */
            TEST_ASSERT(ds4_session_copy_logits(session[b], got, vocab) == vocab);
            TEST_ASSERT(memcmp(got, want, (size_t)vocab * sizeof(*got)) == 0);
        }
    }
    if (!ready) goto cleanup;

    /* "inflight" mode: a post-submission backend failure taints every lane —
     * all invalidated, all reported FAILED.  This is the one failure class
     * whose blast radius is legitimately the whole batch. */
    for (uint32_t i = 0; i < TEST_FAULT_LANES && ready; i++) {
        ready = test_metal_batch_restore(session[i], &base[i], "fault inflight reset");
    }
    if (ready) {
        TEST_ASSERT(setenv("DS4_TEST_DECODE_BATCH_FAIL", "0:0:inflight", 1) == 0);
        ds4_session *lanes[TEST_FAULT_LANES];
        int tokens[TEST_FAULT_LANES];
        ds4_batch_lane_status st[TEST_FAULT_LANES];
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            lanes[b] = session[b];
            tokens[b] = ds4_session_argmax(session[b]);
        }
        err[0] = '\0';
        TEST_ASSERT(ds4_session_eval_batch_status(lanes, tokens, TEST_FAULT_LANES,
                                                  st, err, sizeof(err)) != 0);
        unsetenv("DS4_TEST_DECODE_BATCH_FAIL");
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            TEST_ASSERT(st[b] == DS4_BATCH_LANE_FAILED);
            TEST_ASSERT(ds4_session_pos(session[b]) == 0);
        }
    }
    if (!ready) goto cleanup;

    /* "sticky" mode: one SESSION is persistently rejected on every batch it
     * appears in (its singleton evals still succeed) — the engine-level
     * contract behind the server's batch-exclusion handling.  Rejection must
     * repeat while the session is batched, vanish when it is not, leave the
     * singleton path working, and disarm when the variable is unset. */
    for (uint32_t i = 0; i < TEST_FAULT_LANES && ready; i++) {
        ready = test_metal_batch_restore(session[i], &base[i], "fault sticky reset");
    }
    if (ready) {
        TEST_ASSERT(setenv("DS4_TEST_DECODE_BATCH_FAIL", "0:0:sticky", 1) == 0);
        ds4_session *lanes[TEST_FAULT_LANES];
        int tokens[TEST_FAULT_LANES];
        int pos_before[TEST_FAULT_LANES];
        ds4_batch_lane_status st[TEST_FAULT_LANES];
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            lanes[b] = session[b];
            tokens[b] = ds4_session_argmax(session[b]);
            TEST_ASSERT(tokens[b] == ref_tokens[0][b]);
            pos_before[b] = ds4_session_pos(session[b]);
        }
        /* Two batches containing the sticky session: rejected both times. */
        for (uint32_t attempt = 0; attempt < 2; attempt++) {
            err[0] = '\0';
            TEST_ASSERT(ds4_session_eval_batch_status(lanes, tokens,
                                                      TEST_FAULT_LANES, st,
                                                      err, sizeof(err)) != 0);
            for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
                TEST_ASSERT(st[b] == (b == 0u ? DS4_BATCH_LANE_REJECTED :
                                                DS4_BATCH_LANE_UNTOUCHED));
                TEST_ASSERT(ds4_session_pos(session[b]) == pos_before[b]);
            }
        }
        /* A batch without the sticky session succeeds bitwise. */
        err[0] = '\0';
        TEST_ASSERT(ds4_session_eval_batch_status(lanes + 1, tokens + 1,
                                                  TEST_FAULT_LANES - 1u, st,
                                                  err, sizeof(err)) == 0);
        for (uint32_t b = 1; ready && b < TEST_FAULT_LANES; b++) {
            TEST_ASSERT(st[b - 1u] == DS4_BATCH_LANE_OK);
            const float *want = ref + (size_t)b * (size_t)vocab;  /* step 0 */
            TEST_ASSERT(ds4_session_copy_logits(session[b], got, vocab) == vocab);
            TEST_ASSERT(memcmp(got, want, (size_t)vocab * sizeof(*got)) == 0);
        }
        /* The sticky session's singleton eval is unaffected. */
        err[0] = '\0';
        TEST_ASSERT(ds4_session_eval(session[0], tokens[0],
                                     err, sizeof(err)) == 0);
        TEST_ASSERT(ds4_session_copy_logits(session[0], got, vocab) == vocab);
        TEST_ASSERT(memcmp(got, ref, (size_t)vocab * sizeof(*got)) == 0);
        unsetenv("DS4_TEST_DECODE_BATCH_FAIL");
        /* After unset the marker disarms: the full set batches again. */
        for (uint32_t b = 0; b < TEST_FAULT_LANES; b++) {
            tokens[b] = ds4_session_argmax(session[b]);
            TEST_ASSERT(tokens[b] == ref_tokens[1][b]);
        }
        err[0] = '\0';
        TEST_ASSERT(ds4_session_eval_batch_status(lanes, tokens,
                                                  TEST_FAULT_LANES, st,
                                                  err, sizeof(err)) == 0);
        for (uint32_t b = 0; ready && b < TEST_FAULT_LANES; b++) {
            TEST_ASSERT(st[b] == DS4_BATCH_LANE_OK);
            const float *want = ref +
                ((size_t)1 * TEST_FAULT_LANES + b) * (size_t)vocab;
            TEST_ASSERT(ds4_session_copy_logits(session[b], got, vocab) == vocab);
            TEST_ASSERT(memcmp(got, want, (size_t)vocab * sizeof(*got)) == 0);
        }
    }

cleanup:
    unsetenv("DS4_TEST_DECODE_BATCH_FAIL");
    for (uint32_t i = 0; i < TEST_FAULT_LANES; i++) {
        ds4_session_snapshot_free(&base[i]);
        ds4_session_free(session[i]);
    }
    free(ref);
    free(got);
}

#define TEST_INTERLEAVE_DECODE_LANES 3u

typedef struct {
    ds4_session *decode_lane[TEST_INTERLEAVE_DECODE_LANES];
    uint32_t n_decode;
    uint32_t fired;
} test_interleave_yield_ctx;

/* Mimics worker_prefill_yield()/worker_decode_round() (ds4_server.c): fires
 * between chunks of the session under ds4_session_set_yield(), with no GPU
 * command batch open, and drives real decode steps -- the same batched-eval
 * entry point the server uses -- on other sessions before returning control
 * to the chunk loop. */
static void test_interleave_yield(void *ud, double last_chunk_seconds) {
    (void)last_chunk_seconds;
    test_interleave_yield_ctx *ctx = ud;
    ctx->fired++;
    if (ctx->n_decode == 0) return;
    int tokens[TEST_INTERLEAVE_DECODE_LANES];
    for (uint32_t i = 0; i < ctx->n_decode; i++) {
        tokens[i] = ds4_session_argmax(ctx->decode_lane[i]);
    }
    char err[160] = {0};
    if (ctx->n_decode >= 2) {
        ds4_batch_lane_status st[TEST_INTERLEAVE_DECODE_LANES];
        ds4_session_eval_batch_status(ctx->decode_lane, tokens, ctx->n_decode,
                                      st, err, sizeof(err));
    } else {
        ds4_session_eval(ctx->decode_lane[0], tokens[0], err, sizeof(err));
    }
}

/* Interleave referee: a chunked prefill's logits and full serialized session
 * state must come out bitwise-identical whether or not OTHER sessions run
 * real decode-batch steps between its chunks. DS4_METAL_PREFILL_CHUNK is
 * forced small so a modest fixture prompt crosses several chunk boundaries
 * without the multi-minute wall time a real cold long-context prefill would
 * take -- the boundary mechanics being tested (chunk loop yield, comp-KV
 * pre-grow, batch_* scratch pool lifetime) are the same at any chunk size. */
static void test_metal_prefill_interleave_referee(void) {
    ds4_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (ds4_engine_has_mtp(engine) || test_env_bool("DS4_TEST_SSD_STREAMING")) {
        fprintf(stderr,
                "ds4-test: metal-prefill-interleave skipped (requires non-streaming Metal with MTP disabled)\n");
        return;
    }

    char *saved_chunk = test_save_env("DS4_METAL_PREFILL_CHUNK");
    TEST_ASSERT(setenv("DS4_METAL_PREFILL_CHUNK", "64", 1) == 0);

    const int vocab = ds4_engine_vocab_size(engine);
    TEST_ASSERT(vocab > 0);
    bool ready = vocab > 0;

    ds4_session *decode_lane[TEST_INTERLEAVE_DECODE_LANES] = {0};
    ds4_session *big = NULL;
    ds4_tokens big_prompt = {0};
    float *baseline_logits = NULL, *interleaved_logits = NULL;
    ds4_session_snapshot baseline_snap = {0}, interleaved_snap = {0};
    char err[160] = {0};

    static const char *subjects[TEST_INTERLEAVE_DECODE_LANES] = {
        "quartz", "raven", "sable",
    };
    for (uint32_t i = 0; ready && i < TEST_INTERLEAVE_DECODE_LANES; i++) {
        TEST_ASSERT(ds4_session_create(&decode_lane[i], engine, 256) == 0);
        if (!decode_lane[i]) { ready = false; break; }
        char prompt_text[256];
        snprintf(prompt_text, sizeof(prompt_text),
                 "Return the word %s and then one short sentence about it.",
                 subjects[i]);
        ds4_tokens prompt = {0};
        ds4_encode_chat_prompt(engine, "", prompt_text, DS4_THINK_NONE, &prompt);
        TEST_ASSERT(prompt.len > 0 && prompt.len < 200);
        if (prompt.len <= 0 || prompt.len >= 200 ||
            ds4_session_sync(decode_lane[i], &prompt, err, sizeof(err)) != 0) {
            fprintf(stderr,
                    "ds4-test: prefill-interleave decode lane %u fixture failed: %s\n",
                    i, err);
            TEST_ASSERT(false);
            ready = false;
        }
        ds4_tokens_free(&prompt);
    }
    if (!ready) goto cleanup;

    TEST_ASSERT(ds4_session_create(&big, engine, 2048) == 0);
    if (!big) { ready = false; goto cleanup; }
    {
        char big_text[4096];
        int used = 0;
        for (int r = 0; r < 60 && used < (int)sizeof(big_text) - 96; r++) {
            used += snprintf(big_text + used, (size_t)(sizeof(big_text) - (size_t)used),
                             "Paragraph %d of the prefill interleave referee fixture text. ",
                             r);
        }
        ds4_encode_chat_prompt(engine, "", big_text, DS4_THINK_NONE, &big_prompt);
        /* Must clear several 64-token chunks so the chunk loop's yield fires
         * more than once; must stay under the session's ctx_size. */
        TEST_ASSERT(big_prompt.len > 300 && big_prompt.len < 1800);
        if (big_prompt.len <= 300 || big_prompt.len >= 1800) {
            ready = false;
            goto cleanup;
        }
    }

    baseline_logits = malloc((size_t)vocab * sizeof(float));
    interleaved_logits = malloc((size_t)vocab * sizeof(float));
    TEST_ASSERT(baseline_logits && interleaved_logits);
    if (!baseline_logits || !interleaved_logits) { ready = false; goto cleanup; }

    /* Baseline: uninterrupted -- no yield armed, so this is exactly today's
     * chunked-prefill behavior. */
    err[0] = '\0';
    if (ds4_session_sync(big, &big_prompt, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4-test: prefill-interleave baseline sync failed: %s\n", err);
        TEST_ASSERT(false);
        ready = false;
        goto cleanup;
    }
    TEST_ASSERT(ds4_session_copy_logits(big, baseline_logits, vocab) == vocab);
    TEST_ASSERT(ds4_session_save_snapshot(big, &baseline_snap, err, sizeof(err)) == 0);
    ds4_session_free(big);
    big = NULL;

    /* Interleaved: a fresh session, the identical prompt, but with the yield
     * hook armed so real decode-batch steps for the other lanes run between
     * every chunk. */
    TEST_ASSERT(ds4_session_create(&big, engine, 2048) == 0);
    if (!big) { ready = false; goto cleanup; }
    {
        test_interleave_yield_ctx yctx = {0};
        yctx.n_decode = TEST_INTERLEAVE_DECODE_LANES;
        for (uint32_t i = 0; i < TEST_INTERLEAVE_DECODE_LANES; i++) {
            yctx.decode_lane[i] = decode_lane[i];
        }
        ds4_session_set_yield(big, test_interleave_yield, &yctx);
        err[0] = '\0';
        const int rc = ds4_session_sync(big, &big_prompt, err, sizeof(err));
        ds4_session_set_yield(big, NULL, NULL);
        if (rc != 0) {
            fprintf(stderr, "ds4-test: prefill-interleave interleaved sync failed: %s\n", err);
            TEST_ASSERT(false);
            ready = false;
            goto cleanup;
        }
        /* Sanity: confirm chunking + interleaving actually exercised more
         * than one chunk boundary, not a degenerate single-chunk run. */
        TEST_ASSERT(yctx.fired >= 2);
        TEST_ASSERT(ds4_session_copy_logits(big, interleaved_logits, vocab) == vocab);
        TEST_ASSERT(ds4_session_save_snapshot(big, &interleaved_snap, err, sizeof(err)) == 0);

        TEST_ASSERT(memcmp(baseline_logits, interleaved_logits,
                           (size_t)vocab * sizeof(float)) == 0);
        TEST_ASSERT(baseline_snap.len == interleaved_snap.len);
        TEST_ASSERT(baseline_snap.len > 0 && interleaved_snap.len > 0 &&
                   memcmp(baseline_snap.ptr, interleaved_snap.ptr,
                          (size_t)baseline_snap.len) == 0);
        if (ready) {
            fprintf(stderr,
                    "ds4-test: prefill-interleave referee: %u chunk yields, "
                    "logits + %llu-byte session state bitwise-identical to "
                    "the uninterrupted baseline\n",
                    yctx.fired, (unsigned long long)baseline_snap.len);
        }
    }

cleanup:
    ds4_session_snapshot_free(&baseline_snap);
    ds4_session_snapshot_free(&interleaved_snap);
    free(baseline_logits);
    free(interleaved_logits);
    ds4_tokens_free(&big_prompt);
    if (big) ds4_session_free(big);
    for (uint32_t i = 0; i < TEST_INTERLEAVE_DECODE_LANES; i++) {
        if (decode_lane[i]) ds4_session_free(decode_lane[i]);
    }
    test_restore_env("DS4_METAL_PREFILL_CHUNK", saved_chunk);
}
#endif
#endif

static void test_server_unit_group(void) {
    ds4_server_unit_tests_run();
}

typedef void (*test_fn)(void);

typedef struct {
    const char *flag;
    const char *name;
    const char *desc;
    test_fn fn;
    bool opt_in_only;
} ds4_test_entry;

static const ds4_test_entry test_entries[] = {
#ifndef DS4_NO_GPU
    {"--long-context", "long-context", "long-context story fact-recall regression", test_long_story_fact_recall, false},
    {"--tool-call-quality", "tool-call-quality", "model emits valid DSML tool calls", test_tool_call_quality, false},
    {"--think-tool-recovery", "think-tool-recovery", "forced </think> recovery when a tool call starts inside thinking", test_think_tool_recovery, false},
    {"--logprob-vectors", "logprob-vectors", "official API top-logprob vector comparison on the standard Metal path", test_official_logprob_vectors, false},
    {"--metal-ssd-streaming-cache-pressure", "metal-ssd-streaming-cache-pressure", "Metal SSD-streaming layer-batched decode cache-pressure repro for issue #384", test_metal_ssd_streaming_cache_pressure, false},
    {"--local-golden-vectors", "local-golden-vectors", "local top-k/logit drift regression for long Metal prefill", test_local_golden_vectors, false},
    {"--metal-short-prefill", "metal-short-prefill", "Metal ratio-4 short prefill regression", test_metal_short_prefill_ratio4, false},
    {"--metal-kernels", "metal-kernels", "isolated Metal kernel numeric regressions", test_metal_kernel_group, false},
    {"--metal-tensor-equivalence", "metal-tensor-equivalence", "fast/quality Metal prompt-logit and greedy equivalence", test_metal_mpp_equivalence, false},
    {"--streaming-decode-prefill-correctness", "streaming-decode-prefill-correctness", "streaming decode-style cold prefill drift and repeatability", test_streaming_decode_prefill_correctness, false},
    {"--mtp-verify-depth", "mtp-verify-depth", "MTP speculative verify commits autoregressive-identical tokens at draft depth > 2", test_mtp_verify_depth, false},
#ifdef __APPLE__
    {"--metal-session-batch", "metal-session-batch", "engine-level singleton/batch full-logit referee (opt-in)", test_metal_session_batch_referee, true},
    {"--metal-session-batch-timing", "metal-session-batch-timing", "thermally interleaved singleton/batch timing after exact referee (opt-in)", test_metal_session_batch_timing, true},
    {"--metal-shared-gate-up-batch-timing", "metal-shared-gate-up-batch-timing", "interleaved fused/decomposed shared gate/up full-batch timing (opt-in)", test_metal_shared_gate_up_batch_timing, true},
    {"--metal-session-batch-4k", "metal-session-batch-4k", "4K indexer-path singleton/batch full-logit referee (opt-in)", test_metal_session_batch_4k_referee, true},
    {"--metal-session-batch-fault", "metal-session-batch-fault", "lane-local failure recovery referee: injected fault errors one lane, survivors bitwise-identical (opt-in)", test_metal_session_batch_fault_referee, true},
    {"--metal-prefill-interleave", "metal-prefill-interleave", "chunked-prefill interleave referee: logits + serialized session state bitwise-identical to uninterrupted prefill with real decode steps run on other sessions between chunks (opt-in)", test_metal_prefill_interleave_referee, true},
#endif
#endif
    {"--server", "server", "server parser/rendering/cache unit tests", test_server_unit_group, false},
};

static void test_print_help(const char *prog) {
    printf("Usage: %s [--all | TEST...]\n\n", prog);
    puts("Tests:");
    puts("  --all");
    puts("      Run every standard test. This is the default; opt-in tests are excluded.");
    for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
        printf("  %-20s %s\n", test_entries[i].flag, test_entries[i].desc);
    }
    puts("  --list");
    puts("      Print test names only.");
#ifndef DS4_NO_GPU
    puts("  --metal-mpp-equivalence");
    puts("      Compatibility alias for --metal-tensor-equivalence.");
#endif
    puts("  -h, --help");
    puts("      Show this help.");
    puts("\nEnvironment:");
    puts("  DS4_TEST_MODEL=FILE        Model path. Default: ds4flash.gguf");
    puts("  DS4_TEST_SSD_STREAMING=1   Run model tests through Metal SSD streaming.");
    puts("  DS4_TEST_SSD_STREAMING_CACHE_GB=N  Streaming routed expert cache in GiB.");
    puts("  DS4_TEST_SSD_STREAMING_CACHE_EXPERTS=N  Streaming routed expert cache count.");
    puts("  DS4_TEST_SSD_STREAMING_COLD=1  Skip streaming hot expert preload.");
    puts("  DS4_METAL_DISABLE_STREAMING_COLD_DECODE_PREFILL=1  Force canonical streamed cold prefill.");
    puts("  DS4_TEST_LONG_PROMPT=FILE  Rendered long-context story fact prompt.");
    puts("  DS4_TEST_VECTOR_FILE=FILE  Simple official-vector fixture.");
    puts("  DS4_TEST_LOCAL_GOLDEN_FILE=FILE  Local top-k golden-vector fixture.");
    puts("  DS4_TEST_MPP_EQ_CASE=NAME  Run only Tensor equivalence cases whose id contains NAME.");
}

static const ds4_test_entry *test_find_entry(const char *arg) {
#ifndef DS4_NO_GPU
    if (!strcmp(arg, "--metal-mpp-equivalence")) {
        arg = "--metal-tensor-equivalence";
    }
#endif
    for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
        if (!strcmp(arg, test_entries[i].flag)) return &test_entries[i];
    }
    return NULL;
}

static void test_run_entry(const ds4_test_entry *entry) {
    int before = test_failures;
    fprintf(stderr, "%s:\n", entry->name);
    entry->fn();
    fprintf(stderr, "%s: ", entry->name);
    ds4_log(stderr,
            test_failures == before ? DS4_LOG_OK : DS4_LOG_ERROR,
            "%s",
            test_failures == before ? "OK" : "ERR");
    fputc('\n', stderr);
}

int main(int argc, char **argv) {
    bool run_all = argc == 1;
    bool selected[sizeof(test_entries) / sizeof(test_entries[0])] = {0};

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--all")) {
            run_all = true;
        } else if (!strcmp(argv[i], "--list")) {
            for (size_t j = 0; j < sizeof(test_entries) / sizeof(test_entries[0]); j++) {
                puts(test_entries[j].flag);
            }
            return 0;
        } else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            test_print_help(argv[0]);
            return 0;
        } else {
            const ds4_test_entry *entry = test_find_entry(argv[i]);
            if (!entry) {
                fprintf(stderr, "ds4-test: unknown test switch: %s\n", argv[i]);
                test_print_help(argv[0]);
                return 2;
            }
            selected[(size_t)(entry - test_entries)] = true;
        }
    }

    if (run_all) {
        for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
            if (!test_entries[i].opt_in_only) test_run_entry(&test_entries[i]);
        }
    } else {
        for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
            if (selected[i]) test_run_entry(&test_entries[i]);
        }
    }

#ifndef DS4_NO_GPU
    test_close_engines();
#endif

    if (test_failures) {
        fprintf(stderr, "ds4 tests: %d failure(s)\n", test_failures);
        return 1;
    }
    puts("ds4 tests: ok");
    return 0;
}
