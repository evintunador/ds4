/* =========================================================================
 * Batched control-projection stages: DS4_BSTAGE_ATTN_HC_PRE,
 * DS4_BSTAGE_FFN_HC_PRE_NORM, DS4_BSTAGE_COMPRESSORS, DS4_BSTAGE_INDEXER.
 * =========================================================================
 *
 * These four stages all stream small dense weight matrices per lane:
 *
 *   HC pre (both sides): hc_pre_from_state_one_scratch()'s matvec_f16 over
 *   hc_{attn,ffn}_fn (hc_dim x hc_mix_dim F16, ~n_hc*embd*mix*2 bytes per
 *   layer per side) -- re-read B times per step by the naive stage.
 *
 *   Compressors: two DS4_N_EMBD x width matvecs (kv + gate, F16 in the Flash
 *   GGUF; the loader also admits a Q8_0 pair layout) per compressor per lane
 *   per step -- the matvecs run every step even though a compressed row is
 *   only emitted every compress_ratio steps.
 *
 *   Indexer: indexer_attn_q_b (F16 or Q8_0) and indexer_proj (F16), per lane
 *   on ratio-4 layers whenever the mask is non-trivial.
 *
 * The recipe is the shared one (see ds4_batch_decode.inc): walk each weight
 * matrix's rows ONCE, computing every lane's dot per row via the exact
 * helper the *_one path uses for that tensor type (dot_f16_row for F16 --
 * the same helper matvec_f16_worker and matvec_f16_serial call -- and
 * dot_q8_0_row / dot_q8_0_row_pair via the existing multi helpers for Q8_0).
 * Everything per-lane and stateful (RMSNorms, sinkhorn split, APE bias,
 * compressor state rows and pool/rope/quant tails, indexer rope/QAT and
 * scoring/top-k) runs through the SAME per-lane code as the *_one path:
 * compressor_decode_tail() and indexer_score_topk() are split out of the
 * *_one functions in ds4.c precisely so both paths share one body.
 *
 * Bitwise parity: no lane's own arithmetic sequence changes anywhere; only
 * the weight-row walk is hoisted out of the per-lane loop.  Per-lane inputs
 * and outputs live in each lane's own decode scratch; the only new state is
 * small per-call pointer arrays on the stack.
 */

#define DS4_BATCH_CTRL_MAX_LANES 8

/* ---- F16 multi-lane matvec ---------------------------------------------- */

typedef struct {
    const uint16_t *data;
    uint64_t        in_dim;
    uint32_t        n_lanes;
    const float    *x[DS4_BATCH_CTRL_MAX_LANES];
    float          *out[DS4_BATCH_CTRL_MAX_LANES];
} ds4_batch_matvec_f16_ctx;

/* Row-partitioned like matvec_f16_worker; each worker owns disjoint rows and
 * writes out[b][o] in fixed b-order (no shared accumulators). */
static void ds4_batch_matvec_f16_worker(void *vctx, uint64_t r0, uint64_t r1) {
    ds4_batch_matvec_f16_ctx *ctx = vctx;
    for (uint64_t o = r0; o < r1; o++) {
        const uint16_t *row = ctx->data + o * ctx->in_dim;
        for (uint32_t b = 0; b < ctx->n_lanes; b++) {
            ctx->out[b][o] = dot_f16_row(row, ctx->x[b], ctx->in_dim);
        }
    }
}

/* Batched counterpart of matvec_f16(): each row is loaded once and dotted
 * against every lane's activation with dot_f16_row, the exact helper both
 * matvec_f16 and matvec_f16_serial use, in the same (row, x, in_dim) shape.
 * The parallel threshold mirrors matvec_f16's own formula; it only picks
 * serial vs pooled execution of the same worker, never the math. */
static void ds4_batch_matvec_f16_multi(
        float           **out,
        const ds4_model  *m,
        const ds4_tensor *w,
        const float     **x,
        uint32_t          n_lanes) {
    if (w->type != 1 || w->ndim != 2) ds4_die("expected a 2D F16 tensor");
    if (n_lanes > DS4_BATCH_CTRL_MAX_LANES) ds4_die("batch f16 matvec: too many lanes");

    ds4_batch_matvec_f16_ctx ctx;
    ctx.data = tensor_data(m, w);
    ctx.in_dim = w->dim[0];
    ctx.n_lanes = n_lanes;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ctx.x[b] = x[b];
        ctx.out[b] = out[b];
    }

    const uint64_t out_dim = w->dim[1];
    const uint64_t ops = ctx.in_dim * out_dim;
    const uint64_t min_rows = ops >= 262144 ? 1 : 512;
    ds4_parallel_for_min_rows(out_dim, ds4_batch_matvec_f16_worker, &ctx, min_rows);
}

/* Batched counterpart of matvec_any_decode_scratch()'s dispatch: Q8_0 and
 * F16 (the only types the control projections use) get the batched row walk;
 * anything else falls back to the per-lane matvec_any call the *_one path
 * would have made -- still bitwise, just unbatched. */
static void ds4_batch_matvec_any_multi_decode_scratch(
        float                  **out,
        const ds4_model         *m,
        const ds4_tensor        *w,
        const float            **x,
        ds4_cpu_decode_scratch **scratch,
        uint32_t                 n_lanes) {
    if (w->type == 8 && w->ndim == 2) {
        ds4_batch_matvec_q8_0_multi_decode_scratch(out, m, w, x, scratch, n_lanes);
    } else if (w->type == 1 && w->ndim == 2) {
        ds4_batch_matvec_f16_multi(out, m, w, x, n_lanes);
    } else {
        for (uint32_t b = 0; b < n_lanes; b++) {
            matvec_any(out[b], m, w, x[b]);
        }
    }
}

/* ---- HC pre (attn + ffn sides) ------------------------------------------ */

/* Shared body: per-lane flat RMSNorm, one batched F16 matvec over the HC
 * control projection, then the per-lane sinkhorn split / weighted sum /
 * post+comb copies -- the exact hc_pre_from_state_one_scratch() sequence
 * with only the matvec hoisted. */
static void ds4_batch_hc_pre_multi(
        const ds4_model  *model,
        const ds4_tensor *fn,
        const ds4_tensor *scale_tensor,
        const ds4_tensor *base_tensor,
        const float     **residual_hc,
        float           **out,
        float           **post,
        float           **comb,
        float           **flat,
        uint32_t          n_lanes) {
    const uint32_t n_hc = DS4_N_HC;
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * n_hc;
    if (fn->dim[1] > 24) ds4_die("HC control projection is wider than the fixed mix layout");

    float mix[DS4_BATCH_CTRL_MAX_LANES][24];
    float *mixp[DS4_BATCH_CTRL_MAX_LANES];
    const float *flatc[DS4_BATCH_CTRL_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        rms_norm_no_weight(flat[b], residual_hc[b], hc_dim, DS4_RMS_EPS);
        mixp[b] = mix[b];
        flatc[b] = flat[b];
    }

    ds4_batch_matvec_f16_multi(mixp, model, fn, flatc, n_lanes);

    const float *scale = tensor_data(model, scale_tensor);
    const float *base = tensor_data(model, base_tensor);
    for (uint32_t b = 0; b < n_lanes; b++) {
        float split[24];
        hc_split_sinkhorn_one(split, mix[b], scale, base, (int)n_hc, DS4_N_HC_SINKHORN_ITER, 1.0e-6f);
        hc_weighted_sum_one(out[b], residual_hc[b], split, DS4_N_EMBD, n_hc);
        memcpy(post[b], split + n_hc, n_hc * sizeof(post[b][0]));
        memcpy(comb[b], split + 2 * n_hc, (size_t)n_hc * n_hc * sizeof(comb[b][0]));
    }
}

static void ds4_bstage_batch_attn_hc_pre(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_CTRL_MAX_LANES) ds4_die("batch attn_hc_pre: too many lanes");
    const uint64_t hc_dim = (uint64_t)DS4_N_HC * DS4_N_EMBD;

    const float *residual[DS4_BATCH_CTRL_MAX_LANES];
    float *out[DS4_BATCH_CTRL_MAX_LANES];
    float *post[DS4_BATCH_CTRL_MAX_LANES];
    float *comb[DS4_BATCH_CTRL_MAX_LANES];
    float *flat[DS4_BATCH_CTRL_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        lane->comp_allowed = NULL;
        memcpy(scratch->attn_residual, lane->cur, (size_t)hc_dim * sizeof(float));
        residual[b] = scratch->attn_residual;
        out[b] = scratch->attn_cur;
        post[b] = lane->attn_post;
        comb[b] = lane->attn_comb;
        flat[b] = scratch->hc_flat;
    }
    ds4_batch_hc_pre_multi(model, layer->hc_attn_fn, layer->hc_attn_scale,
                           layer->hc_attn_base, residual, out, post, comb, flat, n_lanes);
}

static void ds4_bstage_batch_ffn_hc_pre_norm(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_CTRL_MAX_LANES) ds4_die("batch ffn_hc_pre_norm: too many lanes");

    const float *residual[DS4_BATCH_CTRL_MAX_LANES];
    float *out[DS4_BATCH_CTRL_MAX_LANES];
    float *post[DS4_BATCH_CTRL_MAX_LANES];
    float *comb[DS4_BATCH_CTRL_MAX_LANES];
    float *flat[DS4_BATCH_CTRL_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        residual[b] = scratch->after_attn_hc;
        out[b] = scratch->ffn_cur;
        post[b] = lane->ffn_post;
        comb[b] = lane->ffn_comb;
        flat[b] = scratch->hc_flat;
    }
    ds4_batch_hc_pre_multi(model, layer->hc_ffn_fn, layer->hc_ffn_scale,
                           layer->hc_ffn_base, residual, out, post, comb, flat, n_lanes);

    const float *ffn_norm_w = tensor_data(model, layer->ffn_norm);
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        rms_norm_weight(scratch->ffn_norm, scratch->ffn_cur, ffn_norm_w, DS4_N_EMBD, DS4_RMS_EPS);
    }
}

/* ---- Compressors --------------------------------------------------------- */

/* One compressor (attn or indexer side) for all lanes: the kv/gate matvec
 * pair batched across lanes, then compressor_decode_tail() per lane -- the
 * same tail the *_one path runs.  Returns per-lane "emitted a row" flags. */
static void ds4_batch_compressor_multi(
        bool             *fired,
        const ds4_model  *model,
        const ds4_tensor *wkv,
        const ds4_tensor *wgate,
        const ds4_tensor *ape,
        const ds4_tensor *norm,
        uint32_t          head_dim,
        uint32_t          compress_ratio,
        uint32_t          il,
        float           **out_comp,
        float           **state_kv,
        float           **state_score,
        const float     **x,
        const uint32_t   *pos,
        ds4_cpu_decode_scratch **scratch,
        uint32_t          n_lanes) {
    const uint32_t coff = compress_ratio == 4 ? 2u : 1u;
    const uint32_t width = coff * head_dim;
    if (width > 2u * DS4_N_HEAD_DIM) ds4_die("compressor scratch width is outside the fixed model layout");

    float *kv_cur[DS4_BATCH_CTRL_MAX_LANES];
    float *sc_cur[DS4_BATCH_CTRL_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        kv_cur[b] = scratch[b]->comp_kv_cur;
        sc_cur[b] = scratch[b]->comp_sc_cur;
    }

    /* Mirror compressor_decode_one_decode_scratch()'s dispatch exactly. */
    if (wkv->type == 8 &&
        wgate->type == 8 &&
        wkv->ndim == 2 &&
        wgate->ndim == 2 &&
        wkv->dim[0] == wgate->dim[0]) {
        ds4_batch_matvec_q8_0_pair_multi_decode_scratch(kv_cur, sc_cur, model, wkv, wgate,
                                                        x, scratch, n_lanes);
    } else {
        ds4_batch_matvec_any_multi_decode_scratch(kv_cur, model, wkv, x, scratch, n_lanes);
        ds4_batch_matvec_any_multi_decode_scratch(sc_cur, model, wgate, x, scratch, n_lanes);
    }

    for (uint32_t b = 0; b < n_lanes; b++) {
        fired[b] = compressor_decode_tail(out_comp[b], model, ape, norm,
                                          state_kv[b], state_score[b],
                                          head_dim, compress_ratio, il, pos[b],
                                          kv_cur[b], sc_cur[b], scratch[b]->comp_pooled);
    }
}

static void ds4_bstage_batch_compressors(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_CTRL_MAX_LANES) ds4_die("batch compressors: too many lanes");

    /* compress_ratio is a per-layer property of the shared model/cache
     * layout; every lane must agree. */
    const uint32_t ratio = lanes[0].cache->layer[il].compress_ratio;
    for (uint32_t b = 1; b < n_lanes; b++) {
        if (lanes[b].cache->layer[il].compress_ratio != ratio) {
            ds4_die("batch compressors: lanes disagree on layer compress ratio");
        }
    }
    if (ratio == 0) return;

    const float *x[DS4_BATCH_CTRL_MAX_LANES];
    float *out_comp[DS4_BATCH_CTRL_MAX_LANES];
    float *state_kv[DS4_BATCH_CTRL_MAX_LANES];
    float *state_score[DS4_BATCH_CTRL_MAX_LANES];
    uint32_t pos[DS4_BATCH_CTRL_MAX_LANES];
    ds4_cpu_decode_scratch *scr[DS4_BATCH_CTRL_MAX_LANES];
    bool fired[DS4_BATCH_CTRL_MAX_LANES];

    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_layer_cache *cache = &lane->cache->layer[il];
        x[b] = lane->scratch->attn_norm;
        out_comp[b] = lane->scratch->comp;
        state_kv[b] = cache->attn_state_kv;
        state_score[b] = cache->attn_state_score;
        pos[b] = lane->pos;
        scr[b] = lane->scratch;
    }
    ds4_batch_compressor_multi(fired, model,
                               layer->attn_compressor_kv, layer->attn_compressor_gate,
                               layer->attn_compressor_ape, layer->attn_compressor_norm,
                               DS4_N_HEAD_DIM, ratio, il,
                               out_comp, state_kv, state_score, x, pos, scr, n_lanes);
    for (uint32_t b = 0; b < n_lanes; b++) {
        if (!fired[b]) continue;
        ds4_layer_cache *cache = &lanes[b].cache->layer[il];
        kv_cache_push_comp(cache->attn_comp_kv, &cache->n_comp, cache->comp_cap,
                           DS4_N_HEAD_DIM, lanes[b].scratch->comp);
    }

    if (ratio != 4) return;

    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_layer_cache *cache = &lane->cache->layer[il];
        out_comp[b] = lane->scratch->index_comp;
        state_kv[b] = cache->index_state_kv;
        state_score[b] = cache->index_state_score;
    }
    ds4_batch_compressor_multi(fired, model,
                               layer->indexer_compressor_kv, layer->indexer_compressor_gate,
                               layer->indexer_compressor_ape, layer->indexer_compressor_norm,
                               DS4_N_INDEXER_HEAD_DIM, ratio, il,
                               out_comp, state_kv, state_score, x, pos, scr, n_lanes);
    for (uint32_t b = 0; b < n_lanes; b++) {
        if (!fired[b]) continue;
        ds4_layer_cache *cache = &lanes[b].cache->layer[il];
        kv_cache_push_comp(cache->index_comp_kv, &cache->n_index_comp, cache->comp_cap,
                           DS4_N_INDEXER_HEAD_DIM, lanes[b].scratch->index_comp);
    }
}

/* ---- Indexer ------------------------------------------------------------- */

static void ds4_bstage_batch_indexer(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_CTRL_MAX_LANES) ds4_die("batch indexer: too many lanes");

    const uint32_t head_dim = DS4_N_INDEXER_HEAD_DIM;
    const uint32_t n_head = DS4_N_INDEXER_HEAD;

    /* Classify lanes exactly as indexer_allowed_decode_one_decode_scratch()'s
     * early returns do; only lanes with a non-trivial mask join the batched
     * matvecs. */
    ds4_batch_lane *part[DS4_BATCH_CTRL_MAX_LANES];
    uint32_t part_top_k[DS4_BATCH_CTRL_MAX_LANES];
    uint32_t n_part = 0;
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        ds4_layer_cache *cache = &lane->cache->layer[il];
        if (cache->compress_ratio != 4) continue;
        const uint32_t n_comp = cache->n_index_comp;
        if (n_comp == 0) {
            lane->comp_allowed = NULL;
            continue;
        }
        if (n_comp > scratch->comp_cap) ds4_die("CPU decode indexer scratch buffer is too small");
        bool *allowed = scratch->index_allowed;
        memset(allowed, 0, (size_t)n_comp * sizeof(allowed[0]));
        const uint32_t top_k = DS4_N_INDEXER_TOP_K < n_comp ? DS4_N_INDEXER_TOP_K : n_comp;
        if (top_k == n_comp) {
            for (uint32_t i = 0; i < n_comp; i++) allowed[i] = true;
            lane->comp_allowed = allowed;
            continue;
        }
        part[n_part] = lane;
        part_top_k[n_part] = top_k;
        n_part++;
    }
    if (n_part == 0) return;

    const float *qr_norm[DS4_BATCH_CTRL_MAX_LANES];
    const float *cur[DS4_BATCH_CTRL_MAX_LANES];
    float *q[DS4_BATCH_CTRL_MAX_LANES];
    float *wts[DS4_BATCH_CTRL_MAX_LANES];
    ds4_cpu_decode_scratch *scr[DS4_BATCH_CTRL_MAX_LANES];
    for (uint32_t i = 0; i < n_part; i++) {
        ds4_cpu_decode_scratch *scratch = part[i]->scratch;
        qr_norm[i] = scratch->qr_norm;
        cur[i] = scratch->attn_norm;
        q[i] = scratch->index_q;
        wts[i] = scratch->index_weights;
        scr[i] = scratch;
    }

    ds4_batch_matvec_any_multi_decode_scratch(q, model, layer->indexer_attn_q_b,
                                              qr_norm, scr, n_part);
    for (uint32_t i = 0; i < n_part; i++) {
        rope_tail_layer_inplace(q[i], n_head, head_dim, DS4_N_ROT, part[i]->pos, il, false);
        dsv4_indexer_qat_rows_inplace_cpu(q[i], n_head, head_dim);
    }
    ds4_batch_matvec_any_multi_decode_scratch(wts, model, layer->indexer_proj,
                                              cur, scr, n_part);
    for (uint32_t i = 0; i < n_part; i++) {
        ds4_batch_lane *lane = part[i];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        ds4_layer_cache *cache = &lane->cache->layer[il];
        indexer_score_topk(scratch->index_allowed, q[i], wts[i], scratch->index_scores,
                           cache->index_comp_kv, cache->n_index_comp, part_top_k[i],
                           n_head, head_dim);
        lane->comp_allowed = scratch->index_allowed;
    }
}
