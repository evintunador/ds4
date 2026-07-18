/* =========================================================================
 * Batched DS4_BSTAGE_LOGITS kernel -- the output head.
 * =========================================================================
 *
 * output_logits_one_decode_scratch() (ds4.c) is: HC collapse (RMSNorm + tiny
 * F16 matvec_f16 + sigmoid gate + hc_weighted_sum_one), an RMSNorm, then one
 * big Q8_0 matvec (n_vocab x n_embd -- weights->output) that dwarfs every
 * other step here. The HC collapse is small and state-dependent per lane
 * (each lane's own HC stream), so it stays strictly per-lane, byte-identical
 * to the *_one path. Only the final matvec is batched: it reuses
 * ds4_batch_dense_proj.inc's ds4_batch_matvec_q8_0_multi_decode_scratch()
 * verbatim (weights->output is a plain 2D Q8_0 tensor, confirmed by
 * output_logits_one_decode_scratch calling matvec_q8_0_decode_scratch on it
 * directly with no matvec_any dispatch) -- weight rows are walked once and
 * dotted against every lane's prequantized activation via dot_q8_0_row, the
 * same helper matvec_q8_0_worker uses for the *_one path.
 *
 * Skip semantics: ds4_bstage_naive_logits skips a lane's ENTIRE stage when
 * lane->logits == NULL (a lane not being sampled this step). This kernel
 * mirrors that exactly: lanes with NULL logits run no per-lane prelude and
 * are excluded from the batched matvec's lane set, so their absence cannot
 * perturb any other lane's accumulation order.
 *
 * Bitwise parity: same reasoning as ds4_batch_dense_proj.inc -- each lane
 * prequantizes its own activation into its own scratch (q8_xq/q8_xscale) via
 * cpu_decode_quantize_q8_0(), and the shared helper's per-row dot is
 * dot_q8_0_row() with the same (row, xq, xscale, in_dim, blocks) shape the
 * *_one path sees; only the row-pointer walk is hoisted out of the per-lane
 * loop, so this does not touch a different -ffast-math specialization.
 *
 * Memory: no stage_scratch needed. Every buffer this stage touches
 * (output_flat/output_pre/output_weights/output_embd/output_norm,
 * q8_xq/q8_xscale) already lives in each lane's own decode scratch. Output
 * goes straight into each lane's caller-owned logits buffer. The only new
 * state is small per-call pointer arrays (<= 8 lanes * 8 bytes each) on the
 * stack.
 */

#define DS4_BATCH_LOGITS_MAX_LANES 8

static void ds4_bstage_batch_logits(
        ds4_batch_driver *drv, const ds4_model *model, const ds4_weights *weights,
        const ds4_layer_weights *layer, uint32_t il,
        ds4_batch_lane *lanes, uint32_t n_lanes) {
    (void)drv; (void)layer; (void)il;
    if (n_lanes == 0) return;
    if (n_lanes > DS4_BATCH_LOGITS_MAX_LANES) ds4_die("batch logits: too many lanes");

    const uint32_t n_hc = DS4_N_HC;
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * n_hc;
    const float *scale = tensor_data(model, weights->output_hc_scale);
    const float *base = tensor_data(model, weights->output_hc_base);
    const float *output_norm_w = tensor_data(model, weights->output_norm);

    const float *norm_x[DS4_BATCH_LOGITS_MAX_LANES];
    float *out[DS4_BATCH_LOGITS_MAX_LANES];
    ds4_cpu_decode_scratch *scr[DS4_BATCH_LOGITS_MAX_LANES];
    uint32_t n_active = 0;

    for (uint32_t b = 0; b < n_lanes; b++) {
        ds4_batch_lane *lane = &lanes[b];
        if (!lane->logits) continue;
        ds4_cpu_decode_scratch *scratch = lane->scratch;

        rms_norm_no_weight(scratch->output_flat, lane->cur, hc_dim, DS4_RMS_EPS);
        matvec_f16(scratch->output_pre, model, weights->output_hc_fn, scratch->output_flat);
        for (uint32_t i = 0; i < n_hc; i++) {
            scratch->output_weights[i] = sigmoid_stable(scratch->output_pre[i] * scale[0] + base[i]) + DS4_HC_EPS;
        }
        hc_weighted_sum_one(scratch->output_embd, lane->cur, scratch->output_weights, DS4_N_EMBD, n_hc);
        rms_norm_weight(scratch->output_norm, scratch->output_embd, output_norm_w, DS4_N_EMBD, DS4_RMS_EPS);

        scr[n_active] = scratch;
        norm_x[n_active] = scratch->output_norm;
        out[n_active] = lane->logits;
        n_active++;
    }
    if (n_active == 0) return;

    ds4_batch_matvec_q8_0_multi_decode_scratch(out, model, weights->output, norm_x, scr, n_active);
}
