/* =========================================================================
 * Batched DS4_BSTAGE_Q_PROJ / DS4_BSTAGE_KV_PROJ kernels.
 * =========================================================================
 *
 * The naive per-lane stage (ds4_bstage_naive_q_proj / _kv_proj in
 * ds4_batch_decode.inc) streams each Q8_0 weight matrix once per lane via
 * matvec_q8_0_decode_scratch().  Both projections are narrow (Q-proj's
 * intermediate rank and KV's head_dim are small; only attn_q_b's out_dim is
 * large), so the weight bytes for a whole stage are re-read from RAM B
 * times per decode step.  This file walks each weight matrix's rows ONCE
 * and, for every row, computes the dot product for every lane before moving
 * to the next row -- the row (and its cache line) is read once and reused
 * B times instead of the weight being re-streamed B times.
 *
 * Bitwise parity: each lane still prequantizes its own activation with
 * cpu_decode_quantize_q8_0() -- the exact function matvec_q8_0_decode_scratch
 * uses -- into that lane's own ds4_cpu_decode_scratch::q8_xq/q8_xscale (no
 * cross-lane buffer sharing).  Each lane's dot product is computed with
 * dot_q8_0_row(), the exact helper matvec_q8_0_worker calls for the *_one
 * path, called with the same (row, xq, xscale, in_dim, blocks) shape it
 * always sees; only the row pointer is hoisted out of the per-lane loop, so
 * this does not touch the intrinsics path dot_q8_0_row_2 uses (see the
 * brief's -ffast-math note) and does not reorder any lane's own summation.
 * RMSNorm / head-RMSNorm stay per-lane and byte-identical to the *_one path.
 *
 * Memory: no stage_scratch needed.  Every buffer this stage touches
 * (q8_xq/q8_xscale, qr, qr_norm, q, kv_raw, kv) already lives in each lane's
 * own decode scratch, sized generously by cpu_decode_scratch_init() for
 * every in_dim this stage uses.  The only new state is small per-call
 * pointer arrays (<= 8 lanes * 8 bytes each), which fit on the stack.
 */

#define DS4_BATCH_PROJ_MAX_LANES 8

typedef struct {
    const uint8_t *data;    /* Q8_0 weight rows                         */
    uint64_t       in_dim;
    uint64_t       blocks;
    uint32_t       n_lanes;
    const int8_t  *xq[DS4_BATCH_PROJ_MAX_LANES];
    const float   *xscale[DS4_BATCH_PROJ_MAX_LANES];
    float         *out[DS4_BATCH_PROJ_MAX_LANES];
} ds4_batch_matvec_q8_0_ctx;

/* Row-partitioned: each worker owns a disjoint row range and writes only
 * out[b][r] for r in its range, in fixed b-order -- satisfies the batch
 * kernel contract's determinism requirement (no shared accumulators). */
static void ds4_batch_matvec_q8_0_worker(void *vctx, uint64_t r0, uint64_t r1) {
    ds4_batch_matvec_q8_0_ctx *ctx = vctx;
    for (uint64_t r = r0; r < r1; r++) {
        const uint8_t *row = ctx->data + r * ctx->blocks * 34;
        for (uint32_t b = 0; b < ctx->n_lanes; b++) {
            ctx->out[b][r] = dot_q8_0_row(row, ctx->xq[b], ctx->xscale[b], ctx->in_dim, ctx->blocks);
        }
    }
}

/* Batched counterpart of matvec_q8_0_decode_scratch(): quantizes each lane's
 * activation into that lane's own scratch (identical call, identical
 * buffer, identical result to the *_one path), then walks w's rows once. */
static void ds4_batch_matvec_q8_0_multi_decode_scratch(
        float                  **out,
        const ds4_model         *m,
        const ds4_tensor        *w,
        const float             **x,
        ds4_cpu_decode_scratch  **scratch,
        uint32_t                 n_lanes) {
    if (w->type != 8 || w->ndim != 2) ds4_die("expected a 2D Q8_0 tensor");
    if (n_lanes > DS4_BATCH_PROJ_MAX_LANES) ds4_die("batch dense proj: too many lanes");

    ds4_batch_matvec_q8_0_ctx ctx;
    ctx.data = tensor_data(m, w);
    ctx.in_dim = w->dim[0];
    ctx.blocks = (ctx.in_dim + 31) / 32;
    ctx.n_lanes = n_lanes;

    for (uint32_t b = 0; b < n_lanes; b++) {
        cpu_decode_quantize_q8_0(scratch[b], x[b], ctx.in_dim);
        ctx.xq[b] = scratch[b]->q8_xq;
        ctx.xscale[b] = scratch[b]->q8_xscale;
        ctx.out[b] = out[b];
    }

    ds4_parallel_for(w->dim[1], ds4_batch_matvec_q8_0_worker, &ctx);
}

/* Q projection: two chained Q8_0 matvecs (attn_q_a -> qr, RMSNorm,
 * attn_q_b -> q) with an intermediate norm.  Each leg is batched across
 * lanes; the chain (and the RMSNorms in between) stays strictly per-lane so
 * lane b's math never depends on any other lane. */
static void ds4_bstage_batch_q_proj(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_PROJ_MAX_LANES) ds4_die("batch q_proj: too many lanes");

    const float *q_a_norm = tensor_data(model, layer->attn_q_a_norm);

    const float *x_norm[DS4_BATCH_PROJ_MAX_LANES];
    float *out_qr[DS4_BATCH_PROJ_MAX_LANES];
    ds4_cpu_decode_scratch *scr[DS4_BATCH_PROJ_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        scr[b] = scratch;
        x_norm[b] = scratch->attn_norm;
        out_qr[b] = scratch->qr;
    }
    ds4_batch_matvec_q8_0_multi_decode_scratch(out_qr, model, layer->attn_q_a, x_norm, scr, n_lanes);

    const float *qr_norm[DS4_BATCH_PROJ_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        rms_norm_weight(scratch->qr_norm, scratch->qr, q_a_norm, DS4_N_LORA_Q, DS4_RMS_EPS);
        qr_norm[b] = scratch->qr_norm;
    }

    float *out_q[DS4_BATCH_PROJ_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) out_q[b] = lanes[b].scratch->q;
    ds4_batch_matvec_q8_0_multi_decode_scratch(out_q, model, layer->attn_q_b, qr_norm, scr, n_lanes);

    for (uint32_t b = 0; b < n_lanes; b++) {
        head_rms_norm_inplace(lanes[b].scratch->q, DS4_N_HEAD, DS4_N_HEAD_DIM, DS4_RMS_EPS);
    }
}

/* KV projection: one Q8_0 matvec (attn_kv -> raw) followed by a learned
 * RMSNorm, kept per-lane. */
static void ds4_bstage_batch_kv_proj(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_PROJ_MAX_LANES) ds4_die("batch kv_proj: too many lanes");

    const float *kv_norm = tensor_data(model, layer->attn_kv_a_norm);

    const float *x_norm[DS4_BATCH_PROJ_MAX_LANES];
    float *out_raw[DS4_BATCH_PROJ_MAX_LANES];
    ds4_cpu_decode_scratch *scr[DS4_BATCH_PROJ_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        scr[b] = scratch;
        x_norm[b] = scratch->attn_norm;
        out_raw[b] = scratch->kv_raw;
    }
    ds4_batch_matvec_q8_0_multi_decode_scratch(out_raw, model, layer->attn_kv, x_norm, scr, n_lanes);

    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        rms_norm_weight(scratch->kv, scratch->kv_raw, kv_norm, DS4_N_HEAD_DIM, DS4_RMS_EPS);
    }
}
