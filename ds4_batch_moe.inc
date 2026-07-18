/* =========================================================================
 * Batched DS4_BSTAGE_MOE_ROUTED kernel (routed mixture-of-experts).
 * =========================================================================
 *
 * layer_routed_moe_one_prealloc() (ds4.c) does, per lane:
 *   1. quantize the FFN-normed activation to Q8_K (routed_xq).
 *   2. pick DS4_N_EXPERT_USED experts (hash lookup by token, or router top-k)
 *      and their combine weights.
 *   3. matvec_experts_mid_prequant(): for every selected expert, IQ2_XXS
 *      gate/up matvecs -> clamp -> SwiGLU -> * router weight, written into
 *      that expert-slot's row of routed_mid_all.  Each slot's row is written
 *      exactly once; nothing is summed across slots here.
 *   4. quantize each slot's mid row to Q8_K (routed_midq).
 *   5. matvec_experts_down_accum_prequant(): Q2_K down matvec, and -- this is
 *      the part that matters for parity -- accumulated as
 *          float acc = 0; for (i = 0; i < n_expert; i++) acc += dot(...); out[row] = acc;
 *      i.e. the fused accumulator worker sums the six experts' down
 *      contributions FOR EACH OUTPUT ROW, in the lane's own top-k selection
 *      order (i = 0..5). This is the accumulation-order hazard the batch
 *      kernel brief calls out explicitly: it is not "independent per-expert
 *      contributions added in some order", it is a specific per-row,
 *      per-lane left-to-right float sum that this kernel must reproduce bit
 *      for bit.
 *
 * Step 3 (mid) has no such hazard: mid_all[slot][row] is a pure function of
 * (expert, row, lane's xq, lane's router weight) with no summation across
 * slots, so grouping the work by expert -- loading each selected expert's
 * gate/up rows once and applying them to every lane that picked that expert
 * -- is bitwise identical to the per-lane loop by construction, regardless
 * of computation order.
 *
 * Step 5 (down) does not have that property: matvec_q2_k_experts_accum_prequant
 * accumulates all of a lane's selected experts into out[row] inside one
 * fused row loop.  To batch it by expert without touching the sum order,
 * this kernel computes each (lane, slot) pair's contribution as its OWN
 * value -- via the exact same ds4_vec_dot_q2_K_q8_K(in_dim, &v, row, midq)
 * call the fused worker makes -- into a per-(lane, slot) scratch cell
 * (grouped-by-expert, so each expert's down rows are read from RAM once and
 * applied to every lane that selected it), then reduces per lane in a
 * second pass: acc = 0; for (slot = 0..n_expert_used-1) acc += contrib[slot];
 * out[row] = acc.  Floating point addition only cares about the sequence of
 * additions, not when each addend was computed, so as long as (a) each v is
 * bitwise identical to what the fused worker would have computed for that
 * (lane, slot, row) and (b) the final reduction adds the slots back in the
 * lane's original selection order 0..n_expert_used-1, the result is bitwise
 * identical to layer_routed_moe_one_prealloc(). This is the decomposition
 * the brief's step 3/4 describes, applied to the specific fused-accumulator
 * shape this stage actually has (verified in ds4.c, not assumed).
 *
 * -ffast-math note: the per-lane reduction loop below sums a short
 * (n_expert_used, currently 6) run of already-materialized floats -- exactly
 * the shape the vectorizer likes to reassociate under -ffast-math, unlike
 * the fused worker's loop where each addend only exists after an opaque
 * (unlikely to inline) NEON dot-product call returns.  `#pragma clang fp
 * reassociate(off)` pins that loop to strict left-to-right summation so it
 * cannot drift from the fused worker's bit pattern.
 *
 * Routing (top-k / hash selection) and Q8_K activation quantization stay
 * strictly per-lane and unbatched, exactly the *_one call sequence -- the
 * brief calls this out explicitly, and there is nothing to amortize there
 * (each lane's router matvec only touches its own tiny ffn_gate_inp read).
 *
 * Only the quant types actually present in ds4flash.gguf are supported here
 * (IQ2_XXS routed gate/up, Q2_K routed down -- verified via gguf-tools
 * against every blk.*.ffn_gate_exps/ffn_down_exps tensor). The *_one path
 * also supports a Q4_K routed-expert variant via matvec_experts_mid_prequant
 * / matvec_experts_down_accum_prequant's dispatch, but that path is dead for
 * this model; adding an unexercised, unverifiable-by-the-referee Q4_K batch
 * worker here would be exactly the kind of code the house style rules out.
 * If a future GGUF uses Q4_K routed experts, this kernel dies with a clear
 * message instead of silently doing the wrong thing.
 *
 * Memory: the only new cross-lane buffer is the per-(lane, slot, row) down
 * contribution scratch, allocated once in the driver's
 * stage_scratch[DS4_BSTAGE_MOE_ROUTED] slot and reused across steps:
 * DS4_BATCH_MOE_MAX_LANES * DS4_N_EMBD * DS4_MAX_EXPERT_USED floats
 * (8 * 4096 * 6 * 4 bytes = 768 KiB at this model's shape), far under the
 * 64 MB budget. Everything else (routed_xq, routed_mid_all, routed_midq,
 * ffn_moe) already lives in each lane's own decode scratch, sized by
 * cpu_decode_scratch_init() exactly as the *_one path needs.  The
 * (lane,slot)<->expert grouping tables are small fixed-size stack arrays
 * (<= DS4_BATCH_MOE_MAX_LANES * DS4_MAX_EXPERT_USED entries plus
 * DS4_MAX_EXPERT-bounded per-expert tables), no heap traffic.
 */

#define DS4_BATCH_MOE_MAX_LANES 8

/* ---- cross-lane down-projection contribution scratch -------------------- */

typedef struct {
    float *contrib; /* [lane][row][slot], DS4_BATCH_MOE_MAX_LANES * DS4_N_EMBD * DS4_MAX_EXPERT_USED */
} ds4_batch_moe_scratch;

static void ds4_batch_moe_scratch_free(void *p) {
    ds4_batch_moe_scratch *s = (ds4_batch_moe_scratch *)p;
    free(s->contrib);
    free(s);
}

/* DS4_N_EMBD is fixed for the lifetime of a loaded model, so first-use sizing
 * is stable for every later call against the same driver. */
static float *ds4_batch_moe_contrib(ds4_batch_driver *drv) {
    if (!drv->stage_scratch[DS4_BSTAGE_MOE_ROUTED]) {
        ds4_batch_moe_scratch *s = xmalloc(sizeof(*s));
        s->contrib = xmalloc((size_t)DS4_BATCH_MOE_MAX_LANES * DS4_N_EMBD *
                             DS4_MAX_EXPERT_USED * sizeof(float));
        drv->stage_scratch[DS4_BSTAGE_MOE_ROUTED] = s;
        drv->stage_scratch_free[DS4_BSTAGE_MOE_ROUTED] = ds4_batch_moe_scratch_free;
    }
    return ((ds4_batch_moe_scratch *)drv->stage_scratch[DS4_BSTAGE_MOE_ROUTED])->contrib;
}

/* ---- grouped-by-expert mid (gate/up, IQ2_XXS) --------------------------- */

typedef struct {
    float             *mid_all[DS4_BATCH_MOE_MAX_LANES];       /* lane's routed_mid_all */
    const block_q8_K  *xq[DS4_BATCH_MOE_MAX_LANES];             /* lane's routed_xq      */
    const float       *expert_weight[DS4_BATCH_MOE_MAX_LANES];  /* lane's per-slot weight */
    const uint8_t     *gate_base[DS4_MAX_EXPERT];
    const uint8_t     *up_base[DS4_MAX_EXPERT];
    uint64_t           gate_row_bytes[DS4_MAX_EXPERT];
    uint64_t           up_row_bytes[DS4_MAX_EXPERT];
    const uint32_t    *sorted_lane;     /* (lane,slot,expert) pairs, expert-major, one entry per pair */
    const uint32_t    *sorted_slot;
    const uint32_t    *sorted_expert;
    float              clamp;
    uint64_t           in_dim;
    uint64_t           out_dim;
} ds4_batch_moe_mid_ctx;

/* Task grid is (pair position, out row) -- total_pairs * out_dim tasks, each
 * costing exactly one dot-product pair, same shape and cost as
 * matvec_iq2_xxs_mid_worker's (slot,row) grid.  Grouping by expert only
 * reorders which position holds which (lane,slot) pair (adjacent positions
 * sharing an expert re-touch that expert's rows moments apart, an L1/L2 hit
 * instead of a fresh RAM read); it does not change task count or per-task
 * cost, so this stays as evenly load-balanced as the naive per-lane calls. */
static void ds4_batch_moe_mid_worker(void *vctx, uint64_t task0, uint64_t task1) {
    ds4_batch_moe_mid_ctx *ctx = vctx;
    for (uint64_t task = task0; task < task1; task++) {
        const uint32_t pos = (uint32_t)(task / ctx->out_dim);
        const uint64_t row = task - (uint64_t)pos * ctx->out_dim;
        const uint32_t expert = ctx->sorted_expert[pos];
        const uint32_t b = ctx->sorted_lane[pos];
        const uint32_t slot = ctx->sorted_slot[pos];

        const block_iq2_xxs *gate_row =
            (const block_iq2_xxs *)(ctx->gate_base[expert] + row * ctx->gate_row_bytes[expert]);
        const block_iq2_xxs *up_row =
            (const block_iq2_xxs *)(ctx->up_base[expert] + row * ctx->up_row_bytes[expert]);

        float gate = 0.0f;
        float up = 0.0f;
        ds4_vec_dot_iq2_xxs_pair_q8_K((int)ctx->in_dim, &gate, &up, gate_row, up_row, ctx->xq[b]);

        if (ctx->clamp > 1.0e-6f) {
            if (gate > ctx->clamp) gate = ctx->clamp;
            if (up > ctx->clamp) up = ctx->clamp;
            if (up < -ctx->clamp) up = -ctx->clamp;
        }
        ctx->mid_all[b][(uint64_t)slot * ctx->out_dim + row] = silu(gate) * up * ctx->expert_weight[b][slot];
    }
}

/* ---- grouped-by-expert down (Q2_K) --------------------------------------- */

typedef struct {
    float             *contrib;                       /* [lane][row][slot] */
    const block_q8_K  *midq[DS4_BATCH_MOE_MAX_LANES];  /* lane's routed_midq */
    uint64_t           midq_blocks;                    /* per-slot stride, in Q8_K blocks */
    const uint8_t     *down_base[DS4_MAX_EXPERT];
    uint64_t           down_row_bytes[DS4_MAX_EXPERT];
    const uint32_t    *sorted_lane;     /* (lane,slot,expert) pairs, expert-major, one entry per pair */
    const uint32_t    *sorted_slot;
    const uint32_t    *sorted_expert;
    uint32_t           n_expert_used;   /* contrib row stride */
    uint64_t           in_dim;          /* down_in_dim (== DS4_N_FF_EXP) */
    uint64_t           out_dim;         /* DS4_N_EMBD */
} ds4_batch_moe_down_ctx;

/* Task grid is (pair position, out row) -- total_pairs * out_dim tasks, each
 * costing exactly one dot product, same shape/cost as
 * matvec_q2_k_accum_worker's inner-loop step. Every (lane,slot,row) cell of
 * `contrib` is written by exactly one task, hence exactly one worker
 * (determinism requirement) -- it does not sum across slots itself, that
 * happens in the lane-ordered reduction below. See the mid worker's comment
 * for why (pair position, row) beats (active-expert, row) for load balance:
 * same reasoning applies here, and this is the down side of the same
 * measured B=4/8 regression. */
static void ds4_batch_moe_down_worker(void *vctx, uint64_t task0, uint64_t task1) {
    ds4_batch_moe_down_ctx *ctx = vctx;
    for (uint64_t task = task0; task < task1; task++) {
        const uint32_t pos = (uint32_t)(task / ctx->out_dim);
        const uint64_t row = task - (uint64_t)pos * ctx->out_dim;
        const uint32_t expert = ctx->sorted_expert[pos];
        const uint32_t b = ctx->sorted_lane[pos];
        const uint32_t slot = ctx->sorted_slot[pos];

        const block_q2_K *br =
            (const block_q2_K *)(ctx->down_base[expert] + row * ctx->down_row_bytes[expert]);
        float v = 0.0f;
        ds4_vec_dot_q2_K_q8_K((int)ctx->in_dim, &v, br, ctx->midq[b] + (uint64_t)slot * ctx->midq_blocks);
        ctx->contrib[((uint64_t)b * ctx->out_dim + row) * ctx->n_expert_used + slot] = v;
    }
}

/* ---- stage entry ---------------------------------------------------------- */

static void ds4_bstage_batch_moe_routed(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)weights; (void)il;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_MOE_MAX_LANES) ds4_die("batch moe_routed: too many lanes");
    if (!drv) ds4_die("batch moe_routed: requires driver stage scratch");

    if (layer->ffn_gate_exps->type != DS4_TENSOR_IQ2_XXS || layer->ffn_up_exps->type != DS4_TENSOR_IQ2_XXS) {
        ds4_die("batch moe_routed: only IQ2_XXS routed gate/up experts are supported");
    }
    if (layer->ffn_down_exps->type != DS4_TENSOR_Q2_K) {
        ds4_die("batch moe_routed: only Q2_K routed down experts are supported");
    }

    const uint64_t expert_in_dim = layer->ffn_gate_exps->dim[0];
    const uint64_t out_dim_mid = layer->ffn_gate_exps->dim[1];
    const uint64_t down_in_dim = layer->ffn_down_exps->dim[0];
    if (expert_in_dim % QK_K != 0) ds4_die("routed expert input is not QK_K aligned");
    if (down_in_dim != DS4_N_FF_EXP || down_in_dim % QK_K != 0) {
        ds4_die("routed expert down input has an unexpected layout");
    }

    const uint32_t n_expert_used = DS4_N_EXPERT_USED;
    if (n_expert_used < 1 || n_expert_used > (uint32_t)DS4_MAX_EXPERT_USED) {
        ds4_die("batch moe_routed: unexpected routed expert count");
    }

    /* ---- Step 1: per-lane routing + Q8_K activation quantize, bitwise ==
     * layer_routed_moe_one_prealloc()'s own sequence (same helper calls, same
     * per-lane buffers -- no lane depends on any other lane here). */
    int sel[DS4_BATCH_MOE_MAX_LANES][DS4_MAX_EXPERT_USED];
    float wt[DS4_BATCH_MOE_MAX_LANES][DS4_MAX_EXPERT_USED];
    const block_q8_K *xq_ptr[DS4_BATCH_MOE_MAX_LANES];
    float *mid_all_ptr[DS4_BATCH_MOE_MAX_LANES];
    block_q8_K *midq_ptr[DS4_BATCH_MOE_MAX_LANES];
    float *out_ptr[DS4_BATCH_MOE_MAX_LANES];

    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        ds4_cpu_decode_scratch *scratch = lane->scratch;
        const float *x = scratch->ffn_norm;

        ds4_quantize_row_q8_K(x, scratch->routed_xq, (int64_t)expert_in_dim);

        if (layer->ffn_gate_tid2eid) {
            layer_hash_selected_experts(sel[b], model, layer, lane->token);
            layer_hash_router_weights_one(wt[b], model, layer, x, sel[b]);
        } else {
            layer_topk_selected_experts(sel[b], wt[b], model, layer, x);
        }

        xq_ptr[b] = scratch->routed_xq;
        mid_all_ptr[b] = scratch->routed_mid_all;
        midq_ptr[b] = scratch->routed_midq;
        out_ptr[b] = scratch->ffn_moe;
    }

    /* ---- Step 2: bucket (lane,slot) pairs by expert id (counting sort,
     * same shape as layer_routed_moe_batch's prefill grouping). */
    uint32_t counts[DS4_MAX_EXPERT + 1];
    memset(counts, 0, sizeof(counts));
    const uint32_t total_pairs = n_lanes * n_expert_used;
    uint32_t pair_lane[DS4_BATCH_MOE_MAX_LANES * DS4_MAX_EXPERT_USED];
    uint32_t pair_slot[DS4_BATCH_MOE_MAX_LANES * DS4_MAX_EXPERT_USED];
    int pair_expert[DS4_BATCH_MOE_MAX_LANES * DS4_MAX_EXPERT_USED];

    for (uint32_t b = 0; b < n_lanes; b++) {
        for (uint32_t i = 0; i < n_expert_used; i++) {
            const uint32_t pid = b * n_expert_used + i;
            const int e = sel[b][i];
            if (e < 0 || (uint32_t)e >= DS4_N_EXPERT) ds4_die("selected expert is outside range");
            pair_lane[pid] = b;
            pair_slot[pid] = i;
            pair_expert[pid] = e;
            counts[(uint32_t)e + 1]++;
        }
    }

    uint32_t cursor[DS4_MAX_EXPERT];
    uint32_t active_expert[DS4_MAX_EXPERT];
    uint32_t n_active = 0;
    for (uint32_t e = 0; e < DS4_N_EXPERT; e++) {
        counts[e + 1] += counts[e];
        cursor[e] = counts[e];
        if (counts[e + 1] != counts[e]) active_expert[n_active++] = e;
    }

    /* Scatter directly into expert-bucketed (lane,slot,expert) arrays, one
     * entry per (lane,slot) pair, expert-major order. `sorted_expert` lets
     * the workers below address each pair's expert in O(1) instead of a
     * begin/end range search, which matters for the next point: the worker
     * task grid is (position-in-this-array, row) -- NOT (active-expert-index,
     * row) -- so every task costs exactly one dot product, same as the naive
     * per-lane workers. Grouping by expert only changes which position holds
     * which pair; it does not change the task count or per-task cost, so
     * ds4_parallel_for's row-range partitioning balances exactly as evenly as
     * it does for the naive per-lane calls. (An earlier version partitioned
     * by (active-expert, row) instead: fewer, expert-sized task blocks whose
     * per-block cost varied with how many lanes shared that expert. With ~20
     * active experts spread over ~18 threads, one thread could land a
     * heavily-shared expert while others got singletons, and the whole
     * dispatch waits on the slowest thread -- measured ~20-30% slower than
     * naive at B=4/8 despite doing the identical total work. This layout
     * fixes that by construction.) Weight-row reuse still happens: pairs
     * sharing an expert are adjacent in this array, so a thread whose chunk
     * covers several of them re-touches the same expert's rows moments
     * apart -- an L1/L2 hit instead of a fresh RAM read, without depending on
     * uneven per-task cost for correctness of the parallel split. */
    uint32_t sorted_lane[DS4_BATCH_MOE_MAX_LANES * DS4_MAX_EXPERT_USED];
    uint32_t sorted_slot[DS4_BATCH_MOE_MAX_LANES * DS4_MAX_EXPERT_USED];
    uint32_t sorted_expert[DS4_BATCH_MOE_MAX_LANES * DS4_MAX_EXPERT_USED];
    for (uint32_t pid = 0; pid < total_pairs; pid++) {
        const uint32_t e = (uint32_t)pair_expert[pid];
        const uint32_t pos = cursor[e]++;
        sorted_lane[pos] = pair_lane[pid];
        sorted_slot[pos] = pair_slot[pid];
        sorted_expert[pos] = e;
    }

    /* ---- Step 3: grouped-by-expert mid (gate/up), no accumulation hazard. */
    ds4_batch_moe_mid_ctx mid_ctx;
    memset(&mid_ctx, 0, sizeof(mid_ctx));
    for (uint32_t ai = 0; ai < n_active; ai++) {
        const uint32_t e = active_expert[ai];
        uint64_t gi, go, ui, uo;
        mid_ctx.gate_base[e] = tensor_expert_bytes(model, layer->ffn_gate_exps, e, &gi, &go, &mid_ctx.gate_row_bytes[e]);
        mid_ctx.up_base[e] = tensor_expert_bytes(model, layer->ffn_up_exps, e, &ui, &uo, &mid_ctx.up_row_bytes[e]);
        if (gi != expert_in_dim || ui != expert_in_dim || go != out_dim_mid || uo != out_dim_mid) {
            ds4_die("batch moe_routed: gate/up expert tensor layout mismatch");
        }
    }
    for (uint32_t b = 0; b < n_lanes; b++) {
        mid_ctx.mid_all[b] = mid_all_ptr[b];
        mid_ctx.xq[b] = xq_ptr[b];
        mid_ctx.expert_weight[b] = wt[b];
    }
    mid_ctx.sorted_lane = sorted_lane;
    mid_ctx.sorted_slot = sorted_slot;
    mid_ctx.sorted_expert = sorted_expert;
    mid_ctx.clamp = DS4_SWIGLU_CLAMP_EXP;
    mid_ctx.in_dim = expert_in_dim;
    mid_ctx.out_dim = out_dim_mid;

    ds4_parallel_for((uint64_t)total_pairs * out_dim_mid, ds4_batch_moe_mid_worker, &mid_ctx);

    /* ---- Step 4: per-lane mid -> Q8_K quantize, bitwise == the *_one loop
     * (`for i in 0..n_expert_used: ds4_quantize_row_q8_K(mid_all+i*down_in_dim, ...)`). */
    const uint64_t midq_blocks = down_in_dim / QK_K;
    for (uint32_t b = 0; b < n_lanes; b++) {
        for (uint32_t slot = 0; slot < n_expert_used; slot++) {
            ds4_quantize_row_q8_K(mid_all_ptr[b] + (uint64_t)slot * down_in_dim,
                                  midq_ptr[b] + (uint64_t)slot * midq_blocks,
                                  (int64_t)down_in_dim);
        }
    }

    /* ---- Step 5: grouped-by-expert down contributions (per lane/slot/row,
     * not yet summed across slots). */
    float *contrib = ds4_batch_moe_contrib(drv);

    ds4_batch_moe_down_ctx down_ctx;
    memset(&down_ctx, 0, sizeof(down_ctx));
    for (uint32_t ai = 0; ai < n_active; ai++) {
        const uint32_t e = active_expert[ai];
        uint64_t di, dd;
        down_ctx.down_base[e] = tensor_expert_bytes(model, layer->ffn_down_exps, e, &di, &dd, &down_ctx.down_row_bytes[e]);
        if (di != down_in_dim || dd != DS4_N_EMBD) {
            ds4_die("batch moe_routed: down expert tensor layout mismatch");
        }
    }
    for (uint32_t b = 0; b < n_lanes; b++) down_ctx.midq[b] = midq_ptr[b];
    down_ctx.midq_blocks = midq_blocks;
    down_ctx.sorted_lane = sorted_lane;
    down_ctx.sorted_slot = sorted_slot;
    down_ctx.sorted_expert = sorted_expert;
    down_ctx.n_expert_used = n_expert_used;
    down_ctx.in_dim = down_in_dim;
    down_ctx.out_dim = DS4_N_EMBD;
    down_ctx.contrib = contrib;

    ds4_parallel_for((uint64_t)total_pairs * DS4_N_EMBD, ds4_batch_moe_down_worker, &down_ctx);

    /* ---- Step 6: per-lane reduction in the lane's ORIGINAL selection order
     * (slot 0..n_expert_used-1) -- reproduces matvec_q2_k_accum_worker's
     * `acc = 0; for (i) acc += v_i; out[row] = acc;` bit for bit. Reassociate
     * is pinned off: this loop sums a short run of already-materialized
     * floats, exactly the shape -ffast-math likes to reorder/vectorize,
     * unlike the fused worker's loop where each addend only exists after an
     * opaque dot-product call returns. */
    for (uint32_t b = 0; b < n_lanes; b++) {
        const float *lane_contrib = contrib + (uint64_t)b * DS4_N_EMBD * n_expert_used;
        float *out = out_ptr[b];
        for (uint64_t row = 0; row < DS4_N_EMBD; row++) {
            const float *cell = lane_contrib + row * n_expert_used;
            float acc = 0.0f;
            {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#elif !defined(DS4_BATCH_MOE_UNPINNED_FP)
#error "Only clang is known to pin this reduction against -ffast-math reassociation. Re-verify bitwise parity with tests/ds4_batch_parity.c on this compiler, then build with -DDS4_BATCH_MOE_UNPINNED_FP."
#endif
                for (uint32_t slot = 0; slot < n_expert_used; slot++) {
                    acc += cell[slot];
                }
            }
            out[row] = acc;
        }
    }
}
