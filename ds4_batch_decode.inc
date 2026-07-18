/* =========================================================================
 * Continuous-batching CPU decode driver (Phase 2 groundwork).
 * =========================================================================
 *
 * One decode step for B independent sequences ("lanes").  Each lane owns its
 * full per-sequence state: KV cache, decode scratch, position, and pending
 * token.  The step is decomposed into fixed stages that mirror
 * layer_forward_raw_swa_one() / layer_ffn_one_decode_scratch() call for call,
 * so a stage implementation that loops lanes and calls the existing *_one
 * kernels is bitwise identical to B independent solo decodes.
 *
 * Batched kernels replace individual stage entries in ds4_batch_impls.  The
 * parity contract (tests/ds4_batch_parity.c) is EXACT bitwise equality with
 * the B=1 kernels for B=1..8 across lane shuffles: a batched kernel must keep
 * each lane's accumulation order identical to the *_one kernel and win purely
 * by reusing weight-block loads across lanes.  Numeric-tolerance comparisons
 * are not acceptable without explicit per-case owner approval (docs/DESIGN.md
 * in ds4-gateway).
 *
 * The per-stage hook exists for the parity harness (lockstep verification and
 * stage timing).  Production callers leave it NULL; the branch is dead there.
 */

typedef enum {
    DS4_BSTAGE_EMBED = 0,       /* embed_token_f16 + hc_from_plain_embedding */
    DS4_BSTAGE_ATTN_HC_PRE,     /* residual copy + HC pre (attn side)        */
    DS4_BSTAGE_ATTN_NORM,       /* attention RMSNorm                         */
    DS4_BSTAGE_Q_PROJ,          /* low-rank Q projection + head RMSNorm      */
    DS4_BSTAGE_KV_PROJ,         /* KV projection + RMSNorm                   */
    DS4_BSTAGE_ROPE_KV_PUSH,    /* rope q/kv, fp8 round, raw KV append       */
    DS4_BSTAGE_COMPRESSORS,     /* attn + indexer compressors and pushes     */
    DS4_BSTAGE_INDEXER,         /* indexer allowed mask (ratio-4 layers)     */
    DS4_BSTAGE_ATTN_ROWS,       /* attention over raw + compressed KV        */
    DS4_BSTAGE_ATTN_OUT,        /* inverse rope + grouped out + HC post      */
    DS4_BSTAGE_FFN_HC_PRE_NORM, /* HC pre (ffn side) + ffn RMSNorm           */
    DS4_BSTAGE_MOE_ROUTED,      /* router + routed experts                   */
    DS4_BSTAGE_FFN_SHARED,      /* shared expert FFN                         */
    DS4_BSTAGE_FFN_POST,        /* moe+shared sum + HC post -> next state    */
    DS4_BSTAGE_LOGITS,          /* output head                               */
    DS4_BSTAGE_COUNT
} ds4_bstage;

static const char *ds4_bstage_names[DS4_BSTAGE_COUNT] = {
    "embed", "attn_hc_pre", "attn_norm", "q_proj", "kv_proj", "rope_kv_push",
    "compressors", "indexer", "attn_rows", "attn_out", "ffn_hc_pre_norm",
    "moe_routed", "ffn_shared", "ffn_post", "logits",
};

/* HC post/comb coefficients use the same fixed capacity as the layer driver's
 * stack arrays; the batch driver asserts n_hc fits at init. */
#define DS4_BATCH_HC_MAX 4

typedef struct {
    ds4_kv_cache           *cache;    /* this lane's full per-layer KV state */
    ds4_cpu_decode_scratch *scratch;  /* this lane's decode scratch arena    */
    uint32_t                pos;      /* position of the token being decoded */
    int                     token;    /* input token id for this step        */
    float                  *logits;   /* out: DS4_N_VOCAB, or NULL           */
    float                  *cur;      /* HC state in, n_hc * n_embd          */
    float                  *next;     /* HC state out, n_hc * n_embd         */

    /* Per-layer transients that layer_forward_raw_swa_one() kept on its own
     * stack; stage decomposition moves them into the lane. */
    float attn_post[DS4_BATCH_HC_MAX];
    float attn_comb[DS4_BATCH_HC_MAX * DS4_BATCH_HC_MAX];
    float ffn_post[DS4_BATCH_HC_MAX];
    float ffn_comb[DS4_BATCH_HC_MAX * DS4_BATCH_HC_MAX];
    bool *comp_allowed;               /* points into scratch->index_allowed  */
} ds4_batch_lane;

typedef struct ds4_batch_driver ds4_batch_driver;

typedef void (*ds4_bstage_fn)(
    ds4_batch_driver        *drv,     /* steering + stage scratch; may be NULL for naive impls */
    const ds4_model         *model,
    const ds4_weights       *weights,
    const ds4_layer_weights *layer,   /* NULL for EMBED / LOGITS */
    uint32_t                 il,      /* 0 for EMBED / LOGITS    */
    ds4_batch_lane          *lanes,
    uint32_t                 n_lanes);

typedef struct {
    ds4_bstage_fn fn[DS4_BSTAGE_COUNT];
} ds4_batch_impls;

typedef void (*ds4_batch_stage_hook)(
    void *ud, ds4_bstage stage, uint32_t il,
    ds4_batch_lane *lanes, uint32_t n_lanes);

struct ds4_batch_driver {
    ds4_batch_impls      impls;
    ds4_batch_stage_hook hook;     /* harness lockstep/verify; NULL in prod */
    void                *hook_ud;
    double              *bench_stage_sec; /* DS4_BSTAGE_COUNT accumulators, or NULL */
    const float         *steering_dirs;
    float                steering_attn_scale;
    float                steering_ffn_scale;

    /* Cross-lane scratch for batched kernels.  A batched stage that needs
     * shared temporaries allocates its slot on first use (sized for the lane
     * count it sees), reuses it across steps, and installs a free fn; naive
     * impls never touch this.  ds4_batch_driver_free_scratch() releases all
     * slots.  No per-step allocation is allowed beyond the first-use init:
     * the production decode loop runs under the allocation guard. */
    void *stage_scratch[DS4_BSTAGE_COUNT];
    void (*stage_scratch_free[DS4_BSTAGE_COUNT])(void *scratch);
};

static DS4_MAYBE_UNUSED void ds4_batch_driver_free_scratch(ds4_batch_driver *drv) {
    for (int st = 0; st < DS4_BSTAGE_COUNT; st++) {
        if (drv->stage_scratch[st] && drv->stage_scratch_free[st]) {
            drv->stage_scratch_free[st](drv->stage_scratch[st]);
        }
        drv->stage_scratch[st] = NULL;
        drv->stage_scratch_free[st] = NULL;
    }
}

static inline const float *ds4_batch_steering_dirs(const ds4_batch_driver *drv) {
    return drv ? drv->steering_dirs : NULL;
}
static inline float ds4_batch_steering_attn(const ds4_batch_driver *drv) {
    return drv ? drv->steering_attn_scale : 0.0f;
}
static inline float ds4_batch_steering_ffn(const ds4_batch_driver *drv) {
    return drv ? drv->steering_ffn_scale : 0.0f;
}

/* ---- Naive per-lane stage implementations ------------------------------
 * Each loops the lanes and calls exactly the code layer_forward_raw_swa_one
 * runs for that slice of the layer.  These are the bitwise reference the
 * real batched kernels are held to, and they stay the implementation for
 * stages whose state is inherently per-lane (attention rows, compressors)
 * until a batched kernel proves a win. */

static void ds4_bstage_naive_embed(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)layer; (void)il;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        embed_token_f16(model, weights, lane->token, lane->scratch->plain);
        hc_from_plain_embedding(lane->cur, lane->scratch->plain, DS4_N_EMBD, DS4_N_HC);
    }
}

static void ds4_bstage_naive_attn_hc_pre(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    const uint64_t hc_dim = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        lane->comp_allowed = NULL;
        memcpy(scratch->attn_residual, lane->cur, (size_t)hc_dim * sizeof(float));
        hc_pre_from_state_one_scratch(model,
                                      layer->hc_attn_fn,
                                      layer->hc_attn_scale,
                                      layer->hc_attn_base,
                                      scratch->attn_residual, scratch->attn_cur,
                                      lane->attn_post, lane->attn_comb,
                                      scratch->hc_flat,
                                      false);
    }
}

static void ds4_bstage_naive_attn_norm(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        layer_attn_norm_one(scratch->attn_norm, model, layer, scratch->attn_cur);
    }
}

static void ds4_bstage_naive_q_proj(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        layer_q_projection_with_lora_one_decode_scratch(model, layer,
                                                        scratch->attn_norm,
                                                        scratch->q,
                                                        scratch->qr_norm,
                                                        scratch);
    }
}

static void ds4_bstage_naive_kv_proj(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        layer_kv_projection_normed_one_decode_scratch(model, layer,
                                                      scratch->attn_norm,
                                                      scratch->kv,
                                                      scratch);
    }
}

static void ds4_bstage_naive_rope_kv_push(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)model; (void)weights; (void)layer;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        rope_tail_layer_inplace(scratch->q, DS4_N_HEAD, DS4_N_HEAD_DIM, DS4_N_ROT, lane->pos, il, false);
        rope_tail_layer_inplace(scratch->kv, DS4_N_HEAD_KV, DS4_N_HEAD_DIM, DS4_N_ROT, lane->pos, il, false);
        dsv4_fp8_kv_quantize_row_inplace_cpu(scratch->kv, DS4_N_HEAD_DIM, DS4_N_ROT);
        kv_cache_push_raw(&lane->cache->layer[il], scratch->kv);
    }
}

static void ds4_bstage_naive_compressors(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        ds4_layer_cache *cache = &lane->cache->layer[il];
        const uint32_t ratio = cache->compress_ratio;
        if (ratio == 0) continue;
        if (compressor_decode_one_decode_scratch(scratch->comp, model,
                                                 layer->attn_compressor_kv,
                                                 layer->attn_compressor_gate,
                                                 layer->attn_compressor_ape,
                                                 layer->attn_compressor_norm,
                                                 scratch->attn_norm,
                                                 cache->attn_state_kv,
                                                 cache->attn_state_score,
                                                 DS4_N_HEAD_DIM,
                                                 ratio,
                                                 il,
                                                 lane->pos,
                                                 scratch)) {
            kv_cache_push_comp(cache->attn_comp_kv, &cache->n_comp, cache->comp_cap,
                               DS4_N_HEAD_DIM, scratch->comp);
        }
        if (ratio == 4) {
            if (compressor_decode_one_decode_scratch(scratch->index_comp, model,
                                                     layer->indexer_compressor_kv,
                                                     layer->indexer_compressor_gate,
                                                     layer->indexer_compressor_ape,
                                                     layer->indexer_compressor_norm,
                                                     scratch->attn_norm,
                                                     cache->index_state_kv,
                                                     cache->index_state_score,
                                                     DS4_N_INDEXER_HEAD_DIM,
                                                     ratio,
                                                     il,
                                                     lane->pos,
                                                     scratch)) {
                kv_cache_push_comp(cache->index_comp_kv, &cache->n_index_comp, cache->comp_cap,
                                   DS4_N_INDEXER_HEAD_DIM, scratch->index_comp);
            }
        }
    }
}

static void ds4_bstage_naive_indexer(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        ds4_layer_cache *cache = &lane->cache->layer[il];
        if (cache->compress_ratio != 4) continue;
        lane->comp_allowed = indexer_allowed_decode_one_decode_scratch(model, layer,
                                                                       scratch->attn_norm,
                                                                       scratch->qr_norm,
                                                                       cache->index_comp_kv,
                                                                       cache->n_index_comp,
                                                                       il, lane->pos,
                                                                       scratch);
    }
}

static void ds4_bstage_naive_attn_rows(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        ds4_layer_cache *cache = &lane->cache->layer[il];
        if (cache->compress_ratio != 0) {
            layer_attention_mixed_one_decode_scratch(scratch->heads, model, layer, scratch->q,
                                                     cache->raw_kv, cache->n_raw,
                                                     cache->attn_comp_kv, cache->n_comp,
                                                     lane->comp_allowed,
                                                     scratch);
        } else {
            layer_attention_rows_one(scratch->heads, model, layer, scratch->q,
                                     cache->raw_kv, cache->n_raw);
        }
    }
}

static void ds4_bstage_naive_attn_out(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)weights;
    const float *dirs = ds4_batch_steering_dirs(drv);
    const float attn_scale = ds4_batch_steering_attn(drv);
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        rope_tail_layer_inplace(scratch->heads, DS4_N_HEAD, DS4_N_HEAD_DIM, DS4_N_ROT, lane->pos, il, true);
        layer_grouped_out_one_decode_scratch(scratch->attn_out, model, layer, scratch->heads, scratch);
        cpu_directional_steering_project_rows(scratch->attn_out, dirs, il, 1, attn_scale);
        hc_post_one(scratch->after_attn_hc, scratch->attn_out, scratch->attn_residual,
                    lane->attn_post, lane->attn_comb, DS4_N_EMBD, DS4_N_HC);
    }
}

static void ds4_bstage_naive_ffn_hc_pre_norm(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    const float *ffn_norm = tensor_data(model, layer->ffn_norm);
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        hc_pre_from_state_one_scratch(model,
                                      layer->hc_ffn_fn,
                                      layer->hc_ffn_scale,
                                      layer->hc_ffn_base,
                                      scratch->after_attn_hc, scratch->ffn_cur,
                                      lane->ffn_post, lane->ffn_comb,
                                      scratch->hc_flat,
                                      false);
        rms_norm_weight(scratch->ffn_norm, scratch->ffn_cur, ffn_norm, DS4_N_EMBD, DS4_RMS_EPS);
    }
}

static void ds4_bstage_naive_moe_routed(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        layer_routed_moe_one_prealloc(scratch->ffn_moe,
                                      model,
                                      layer,
                                      scratch->ffn_norm,
                                      il,
                                      lane->token,
                                      DS4_SWIGLU_CLAMP_EXP,
                                      scratch->routed_mid_all,
                                      scratch->routed_xq,
                                      scratch->routed_midq);
    }
}

static void ds4_bstage_naive_ffn_shared(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        layer_shared_ffn_one_decode_scratch(scratch->ffn_shared, model, layer,
                                            scratch->ffn_norm, scratch);
    }
}

static void ds4_bstage_naive_ffn_post(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)model; (void)weights; (void)layer;
    const float *dirs = ds4_batch_steering_dirs(drv);
    const float ffn_scale = ds4_batch_steering_ffn(drv);
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        for (uint32_t i = 0; i < DS4_N_EMBD; i++) {
            scratch->ffn_out[i] = scratch->ffn_moe[i] + scratch->ffn_shared[i];
        }
        cpu_directional_steering_project_rows(scratch->ffn_out, dirs, il, 1, ffn_scale);
        hc_post_one(lane->next, scratch->ffn_out, scratch->after_attn_hc,
                    lane->ffn_post, lane->ffn_comb, DS4_N_EMBD, DS4_N_HC);
    }
}

static void ds4_bstage_naive_logits(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)layer; (void)il;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        if (!lane->logits) continue;
        output_logits_one_decode_scratch(lane->logits, model, weights, lane->cur, lane->scratch);
    }
}

static DS4_MAYBE_UNUSED ds4_batch_impls ds4_batch_impls_naive(void) {
    ds4_batch_impls impls;
    impls.fn[DS4_BSTAGE_EMBED]           = ds4_bstage_naive_embed;
    impls.fn[DS4_BSTAGE_ATTN_HC_PRE]     = ds4_bstage_naive_attn_hc_pre;
    impls.fn[DS4_BSTAGE_ATTN_NORM]       = ds4_bstage_naive_attn_norm;
    impls.fn[DS4_BSTAGE_Q_PROJ]          = ds4_bstage_naive_q_proj;
    impls.fn[DS4_BSTAGE_KV_PROJ]         = ds4_bstage_naive_kv_proj;
    impls.fn[DS4_BSTAGE_ROPE_KV_PUSH]    = ds4_bstage_naive_rope_kv_push;
    impls.fn[DS4_BSTAGE_COMPRESSORS]     = ds4_bstage_naive_compressors;
    impls.fn[DS4_BSTAGE_INDEXER]         = ds4_bstage_naive_indexer;
    impls.fn[DS4_BSTAGE_ATTN_ROWS]       = ds4_bstage_naive_attn_rows;
    impls.fn[DS4_BSTAGE_ATTN_OUT]        = ds4_bstage_naive_attn_out;
    impls.fn[DS4_BSTAGE_FFN_HC_PRE_NORM] = ds4_bstage_naive_ffn_hc_pre_norm;
    impls.fn[DS4_BSTAGE_MOE_ROUTED]      = ds4_bstage_naive_moe_routed;
    impls.fn[DS4_BSTAGE_FFN_SHARED]      = ds4_bstage_naive_ffn_shared;
    impls.fn[DS4_BSTAGE_FFN_POST]        = ds4_bstage_naive_ffn_post;
    impls.fn[DS4_BSTAGE_LOGITS]          = ds4_bstage_naive_logits;
    return impls;
}

/* Batched kernel implementations live in per-stage include files below and
 * override their entry in ds4_batch_impls_best() as they land and pass the
 * parity harness. */

#include "ds4_batch_dense_proj.inc"
#include "ds4_batch_attn_ffn.inc"
#include "ds4_batch_control.inc"
#include "ds4_batch_moe.inc"
#include "ds4_batch_head.inc"

/* Every stage that streams shared weights has a batched kernel here.  The
 * stages left on their naive impls are per-lane BY CONSTRUCTION -- there is
 * no cross-lane-shareable read for a batched kernel to amortize, so the
 * naive per-lane loop IS the batched form:
 *
 *   EMBED        one embedding-row gather per lane (rows differ per token)
 *                plus per-lane HC memcpy fan-out.
 *   ATTN_NORM    one RMSNorm per lane; the only shared read is the 16KB
 *                norm-weight vector, L2-resident regardless.
 *   ROPE_KV_PUSH pos-dependent elementwise rotate + per-lane KV append.
 *   ATTN_ROWS    attention over the lane's OWN KV cache; no two lanes read
 *                the same data.
 *   FFN_POST     per-lane elementwise sum + HC post with per-lane post/comb
 *                coefficients.
 */
static DS4_MAYBE_UNUSED ds4_batch_impls ds4_batch_impls_best(void) {
    ds4_batch_impls impls = ds4_batch_impls_naive();
    impls.fn[DS4_BSTAGE_ATTN_HC_PRE]     = ds4_bstage_batch_attn_hc_pre;
    impls.fn[DS4_BSTAGE_Q_PROJ]          = ds4_bstage_batch_q_proj;
    impls.fn[DS4_BSTAGE_KV_PROJ]         = ds4_bstage_batch_kv_proj;
    impls.fn[DS4_BSTAGE_COMPRESSORS]     = ds4_bstage_batch_compressors;
    impls.fn[DS4_BSTAGE_INDEXER]         = ds4_bstage_batch_indexer;
    impls.fn[DS4_BSTAGE_ATTN_OUT]        = ds4_bstage_batch_attn_out;
    impls.fn[DS4_BSTAGE_FFN_HC_PRE_NORM] = ds4_bstage_batch_ffn_hc_pre_norm;
    impls.fn[DS4_BSTAGE_MOE_ROUTED]      = ds4_bstage_batch_moe_routed;
    impls.fn[DS4_BSTAGE_FFN_SHARED]      = ds4_bstage_batch_ffn_shared;
    impls.fn[DS4_BSTAGE_LOGITS]          = ds4_bstage_batch_logits;
    return impls;
}

/* One decode step for all lanes.  On return each lane's cur holds the final
 * HC state, logits (if non-NULL) hold the step logits, and the lane's KV
 * cache has absorbed this token.  The caller samples, sets lane->token and
 * advances lane->pos before the next step. */
static DS4_MAYBE_UNUSED void ds4_batch_decode_step(
        ds4_batch_driver  *drv,
        const ds4_model   *model,
        const ds4_weights *weights,
        ds4_batch_lane    *lanes,
        uint32_t           n_lanes) {
    if (DS4_N_HC > DS4_BATCH_HC_MAX) {
        ds4_die("batch decode: n_hc exceeds DS4_BATCH_HC_MAX");
    }

#define DS4_BATCH_RUN_STAGE(stage_id, layer_ptr, il_val)                        \
    do {                                                                        \
        const double t0__ = drv->bench_stage_sec ? now_sec() : 0.0;             \
        drv->impls.fn[stage_id](drv, model, weights, (layer_ptr), (il_val),     \
                                lanes, n_lanes);                                \
        if (drv->bench_stage_sec) drv->bench_stage_sec[stage_id] += now_sec() - t0__; \
        if (drv->hook) drv->hook(drv->hook_ud, (stage_id), (il_val), lanes, n_lanes); \
    } while (0)

    DS4_BATCH_RUN_STAGE(DS4_BSTAGE_EMBED, NULL, 0);

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *layer = &weights->layer[il];
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_ATTN_HC_PRE, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_ATTN_NORM, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_Q_PROJ, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_KV_PROJ, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_ROPE_KV_PUSH, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_COMPRESSORS, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_INDEXER, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_ATTN_ROWS, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_ATTN_OUT, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_FFN_HC_PRE_NORM, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_MOE_ROUTED, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_FFN_SHARED, layer, il);
        DS4_BATCH_RUN_STAGE(DS4_BSTAGE_FFN_POST, layer, il);
        for (uint32_t b = 0; b < n_lanes; b++) {
            float *tmp = lanes[b].cur;
            lanes[b].cur = lanes[b].next;
            lanes[b].next = tmp;
        }
    }

    DS4_BATCH_RUN_STAGE(DS4_BSTAGE_LOGITS, NULL, 0);

#undef DS4_BATCH_RUN_STAGE
}
