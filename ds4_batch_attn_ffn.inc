/* =========================================================================
 * Batched DS4_BSTAGE_ATTN_OUT / DS4_BSTAGE_FFN_SHARED kernels.
 * =========================================================================
 *
 * ATTN_OUT: inverse rope + steering + hc_post stay strictly per-lane (rope is
 * pos-dependent, steering/hc_post are cheap elementwise ops with nothing to
 * amortize across lanes). The two weight-streaming matvecs inside
 * layer_grouped_out_one_decode_scratch -- the grouped LoRA-out projection
 * (attn_output_a, 8 groups x rank 1024) and the dense attn_output_b -- are
 * batched: each weight row is loaded once and applied to every lane's
 * quantized activation before moving to the next row.  attn_output_b is a
 * plain 2D Q8_0 matvec, so it reuses ds4_batch_dense_proj.inc's
 * ds4_batch_matvec_q8_0_multi_decode_scratch() verbatim.  attn_output_a is
 * grouped (each output row only depends on its own group's slice of the
 * input), so it needs its own worker; the row layout is group-major
 * (tensor_row == group*rank + row_in_group == the linear output index),
 * matching matvec_q8_0_grouped_worker in ds4.c exactly.
 *
 * FFN_SHARED: gate and up share one input and are dotted together via
 * dot_q8_0_row_pair (the same pair helper matvec_q8_0_pair_decode_scratch
 * uses) -- batched the same way, one pass over both weight matrices' rows
 * applying dot_q8_0_row_pair to every lane.  swiglu stays per-lane
 * (elementwise, no weight streaming to amortize).  The down projection is a
 * plain dense Q8_0 matvec, batched via the shared
 * ds4_batch_matvec_q8_0_multi_decode_scratch() helper.
 *
 * Bitwise parity: every per-row dot goes through the exact helper the *_one
 * path uses for that leg (dot_q8_0_row for attn_output_a/attn_output_b,
 * dot_q8_0_row_pair for gate/up) with the same (row, xq, xscale, in_dim,
 * blocks) shape; only the row-pointer walk is hoisted out of the per-lane
 * loop, so the -ffast-math specialization at this call site is the same one
 * the *_one path already hits.  Each lane prequantizes its own activation
 * into its own scratch (q8_xq/q8_xscale) via the same
 * quantize_q8_0_activation / cpu_decode_quantize_q8_0 calls the *_one path
 * uses -- no cross-lane buffer sharing, and no lane's summation is reordered.
 *
 * Memory: no stage_scratch needed.  attn_low/attn_out/shared_gate/shared_up/
 * shared_mid/q8_xq/q8_xscale all already live in each lane's own decode
 * scratch, sized generously by cpu_decode_scratch_init(). The only new state
 * is small per-call pointer arrays (<= 8 lanes * 8 bytes each), which fit on
 * the stack.
 */

#define DS4_BATCH_ATTN_FFN_MAX_LANES 8

/* ---- attn_output_a: grouped LoRA-out projection, batched across lanes --- */

typedef struct {
    const uint8_t *data;    /* Q8_0 weight rows, group-major                */
    uint64_t       group_dim;
    uint64_t       rank;
    uint64_t       blocks;
    uint32_t       n_lanes;
    const int8_t  *xq[DS4_BATCH_ATTN_FFN_MAX_LANES];     /* n_groups*blocks*32 each */
    const float   *xscale[DS4_BATCH_ATTN_FFN_MAX_LANES]; /* n_groups*blocks each    */
    float         *out[DS4_BATCH_ATTN_FFN_MAX_LANES];
} ds4_batch_grouped_ctx;

/* Row-partitioned like matvec_q8_0_grouped_worker: idx is both the linear
 * output index and the tensor row (group-major layout: tensor_row ==
 * group*rank + row_in_group == idx). Each worker owns a disjoint idx range
 * and writes only out[b][idx] for b in fixed order -- satisfies the batch
 * kernel contract's determinism requirement (no shared accumulators). */
static void ds4_batch_grouped_worker(void *vctx, uint64_t r0, uint64_t r1) {
    ds4_batch_grouped_ctx *ctx = vctx;
    for (uint64_t idx = r0; idx < r1; idx++) {
        const uint64_t group = idx / ctx->rank;
        const uint8_t *row = ctx->data + idx * ctx->blocks * 34;
        for (uint32_t b = 0; b < ctx->n_lanes; b++) {
            const int8_t *xq = ctx->xq[b] + group * ctx->blocks * 32;
            const float *xscale = ctx->xscale[b] + group * ctx->blocks;
            ctx->out[b][idx] = dot_q8_0_row(row, xq, xscale, ctx->group_dim, ctx->blocks);
        }
    }
}

/* Batched counterpart of matvec_q8_0_grouped_rows_decode_scratch(): each
 * lane quantizes its own per-group activation into its own scratch (same
 * calls, same buffers, same order as the *_one path), then the grouped
 * weight rows are walked once and applied to every lane. */
static void ds4_batch_matvec_q8_0_grouped_multi_decode_scratch(
        float                  **out,
        const ds4_model         *m,
        const ds4_tensor        *w,
        const float             **x,
        ds4_cpu_decode_scratch  **scratch,
        uint32_t                 n_groups,
        uint64_t                 group_dim,
        uint64_t                 rank,
        uint32_t                 n_lanes) {
    if (w->type != 8 || w->ndim != 2) ds4_die("expected a 2D Q8_0 tensor");
    if (w->dim[0] != group_dim || w->dim[1] < (uint64_t)n_groups * rank) {
        ds4_die("grouped Q8_0 tensor has an unexpected layout");
    }
    if (n_lanes > DS4_BATCH_ATTN_FFN_MAX_LANES) ds4_die("batch attn_out: too many lanes");

    ds4_batch_grouped_ctx ctx;
    ctx.data = tensor_data(m, w);
    ctx.group_dim = group_dim;
    ctx.rank = rank;
    ctx.blocks = (group_dim + 31) / 32;
    ctx.n_lanes = n_lanes;

    for (uint32_t b = 0; b < n_lanes; b++) {
        if ((uint64_t)n_groups * group_dim > scratch[b]->q8_cap) {
            ds4_die("CPU decode grouped Q8_0 scratch buffer is too small");
        }
        for (uint32_t g = 0; g < n_groups; g++) {
            quantize_q8_0_activation(x[b] + (uint64_t)g * group_dim,
                                     scratch[b]->q8_xq + (uint64_t)g * ctx.blocks * 32,
                                     scratch[b]->q8_xscale + (uint64_t)g * ctx.blocks,
                                     group_dim);
        }
        ctx.xq[b] = scratch[b]->q8_xq;
        ctx.xscale[b] = scratch[b]->q8_xscale;
        ctx.out[b] = out[b];
    }

    ds4_parallel_for((uint64_t)n_groups * rank, ds4_batch_grouped_worker, &ctx);
}

/* ---- gate/up pair: shared expert FFN, batched across lanes ------------- */

typedef struct {
    const uint8_t *data0;   /* gate weight rows */
    const uint8_t *data1;   /* up weight rows   */
    uint64_t       in_dim;
    uint64_t       blocks;
    uint32_t       n_lanes;
    const int8_t  *xq[DS4_BATCH_ATTN_FFN_MAX_LANES];
    const float   *xscale[DS4_BATCH_ATTN_FFN_MAX_LANES];
    float         *out0[DS4_BATCH_ATTN_FFN_MAX_LANES];
    float         *out1[DS4_BATCH_ATTN_FFN_MAX_LANES];
} ds4_batch_pair_ctx;

static void ds4_batch_pair_worker(void *vctx, uint64_t r0, uint64_t r1) {
    ds4_batch_pair_ctx *ctx = vctx;
    for (uint64_t r = r0; r < r1; r++) {
        const uint8_t *row0 = ctx->data0 + r * ctx->blocks * 34;
        const uint8_t *row1 = ctx->data1 + r * ctx->blocks * 34;
        for (uint32_t b = 0; b < ctx->n_lanes; b++) {
            dot_q8_0_row_pair(row0, row1, ctx->xq[b], ctx->xscale[b], ctx->in_dim, ctx->blocks,
                              &ctx->out0[b][r], &ctx->out1[b][r]);
        }
    }
}

/* Batched counterpart of matvec_q8_0_pair_decode_scratch(): each lane
 * quantizes its own activation once (shared by both gate and up, exactly as
 * the *_one path does), then gate/up weight rows are walked once across all
 * lanes via dot_q8_0_row_pair -- the same pair helper the *_one path uses. */
static void ds4_batch_matvec_q8_0_pair_multi_decode_scratch(
        float                  **out0,
        float                  **out1,
        const ds4_model         *m,
        const ds4_tensor        *w0,
        const ds4_tensor        *w1,
        const float             **x,
        ds4_cpu_decode_scratch  **scratch,
        uint32_t                 n_lanes) {
    if (w0->type != 8 || w1->type != 8 || w0->ndim != 2 || w1->ndim != 2) {
        ds4_die("expected two 2D Q8_0 tensors");
    }
    if (w0->dim[0] != w1->dim[0] || w0->dim[1] != w1->dim[1]) {
        ds4_die("paired Q8_0 tensors do not have the same shape");
    }
    if (n_lanes > DS4_BATCH_ATTN_FFN_MAX_LANES) ds4_die("batch ffn_shared: too many lanes");

    ds4_batch_pair_ctx ctx;
    ctx.data0 = tensor_data(m, w0);
    ctx.data1 = tensor_data(m, w1);
    ctx.in_dim = w0->dim[0];
    ctx.blocks = (ctx.in_dim + 31) / 32;
    ctx.n_lanes = n_lanes;

    for (uint32_t b = 0; b < n_lanes; b++) {
        cpu_decode_quantize_q8_0(scratch[b], x[b], ctx.in_dim);
        ctx.xq[b] = scratch[b]->q8_xq;
        ctx.xscale[b] = scratch[b]->q8_xscale;
        ctx.out0[b] = out0[b];
        ctx.out1[b] = out1[b];
    }

    ds4_parallel_for(w0->dim[1], ds4_batch_pair_worker, &ctx);
}

/* ---- stage entries ------------------------------------------------------ */

static void ds4_bstage_batch_attn_out(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)weights;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_ATTN_FFN_MAX_LANES) ds4_die("batch attn_out: too many lanes");
    const float *dirs = ds4_batch_steering_dirs(drv);
    const float attn_scale = ds4_batch_steering_attn(drv);

    const uint32_t n_groups = 8;
    const uint32_t group_heads = DS4_N_HEAD / n_groups;
    const uint32_t group_dim = DS4_N_HEAD_DIM * group_heads;
    const uint32_t rank = 1024;

    /* rope is per-lane and pos-dependent -- keep it exactly as the naive
     * path runs it before any weight streaming. */
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        rope_tail_layer_inplace(scratch->heads, DS4_N_HEAD, DS4_N_HEAD_DIM, DS4_N_ROT, lanes[b].pos, il, true);
    }

    const float *heads[DS4_BATCH_ATTN_FFN_MAX_LANES];
    float *attn_low[DS4_BATCH_ATTN_FFN_MAX_LANES];
    ds4_cpu_decode_scratch *scr[DS4_BATCH_ATTN_FFN_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        scr[b] = scratch;
        heads[b] = scratch->heads;
        attn_low[b] = scratch->attn_low;
        /* mirrors layer_grouped_out_one_decode_scratch's memset before the
         * grouped matvec -- dead once every element is written below, but
         * kept so this stage's memory-write sequence matches the *_one path
         * exactly per lane. */
        memset(scratch->attn_low, 0, (size_t)n_groups * rank * sizeof(scratch->attn_low[0]));
    }
    ds4_batch_matvec_q8_0_grouped_multi_decode_scratch(attn_low, model, layer->attn_output_a,
                                                        heads, scr, n_groups, group_dim, rank, n_lanes);

    const float *low_x[DS4_BATCH_ATTN_FFN_MAX_LANES];
    float *attn_out[DS4_BATCH_ATTN_FFN_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        low_x[b] = lanes[b].scratch->attn_low;
        attn_out[b] = lanes[b].scratch->attn_out;
    }
    ds4_batch_matvec_q8_0_multi_decode_scratch(attn_out, model, layer->attn_output_b, low_x, scr, n_lanes);

    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        cpu_directional_steering_project_rows(scratch->attn_out, dirs, il, 1, attn_scale);
        hc_post_one(scratch->after_attn_hc, scratch->attn_out, scratch->attn_residual,
                    lane->attn_post, lane->attn_comb, DS4_N_EMBD, DS4_N_HC);
    }
}

static void ds4_bstage_batch_ffn_shared(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)weights; (void)il;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_ATTN_FFN_MAX_LANES) ds4_die("batch ffn_shared: too many lanes");

    const uint64_t in_dim = layer->ffn_gate_shexp->dim[0];
    if (layer->ffn_up_shexp->type != 8 ||
        layer->ffn_gate_shexp->type != 8 ||
        layer->ffn_up_shexp->dim[0] != in_dim) {
        ds4_die("shared expert gate/up tensors do not share a Q8_0 input layout");
    }

    const float *x_norm[DS4_BATCH_ATTN_FFN_MAX_LANES];
    float *gate[DS4_BATCH_ATTN_FFN_MAX_LANES];
    float *up[DS4_BATCH_ATTN_FFN_MAX_LANES];
    ds4_cpu_decode_scratch *scr[DS4_BATCH_ATTN_FFN_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        scr[b] = scratch;
        x_norm[b] = scratch->ffn_norm;
        gate[b] = scratch->shared_gate;
        up[b] = scratch->shared_up;
    }
    ds4_batch_matvec_q8_0_pair_multi_decode_scratch(gate, up, model,
                                                     layer->ffn_gate_shexp, layer->ffn_up_shexp,
                                                     x_norm, scr, n_lanes);

    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_cpu_decode_scratch *scratch = lanes[b].scratch;
        swiglu(scratch->shared_mid, scratch->shared_gate, scratch->shared_up, DS4_N_FF_EXP,
               DS4_SWIGLU_CLAMP_EXP);
    }

    const float *mid_x[DS4_BATCH_ATTN_FFN_MAX_LANES];
    float *out[DS4_BATCH_ATTN_FFN_MAX_LANES];
    for (uint32_t b = 0; b < n_lanes; b++) {
        mid_x[b] = lanes[b].scratch->shared_mid;
        out[b] = lanes[b].scratch->ffn_shared;
    }
    ds4_batch_matvec_q8_0_multi_decode_scratch(out, model, layer->ffn_down_shexp, mid_x, scr, n_lanes);
}
