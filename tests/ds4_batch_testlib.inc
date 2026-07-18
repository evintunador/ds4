/* Shared helpers for the batch-decode test programs (ds4_batch_parity,
 * ds4_batch_eval).  Include after ds4.c so the cache internals are visible.
 * Kept in one place because the KV-cache clone must track the cache layout
 * exactly; two drifting copies would be a silent-corruption hazard. */

static char *bt_read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (len < 0) { fclose(fp); return NULL; }
    char *buf = xmalloc((size_t)len + 1);
    if (len > 0 && fread(buf, 1, (size_t)len, fp) != (size_t)len) {
        fclose(fp); free(buf); return NULL;
    }
    fclose(fp);
    buf[len] = 0;
    if (out_len) *out_len = (size_t)len;
    return buf;
}

static void bt_layer_cache_state_sizes(const ds4_layer_cache *lc,
                                       uint64_t *attn_state_n,
                                       uint64_t *index_state_n) {
    const uint32_t ratio = lc->compress_ratio;
    *attn_state_n = 0;
    *index_state_n = 0;
    if (ratio == 0) return;
    const uint32_t coff = ratio == 4 ? 2u : 1u;
    *attn_state_n = (uint64_t)(coff * DS4_N_HEAD_DIM) * (coff * ratio);
    if (ratio == 4) {
        *index_state_n = (uint64_t)(coff * DS4_N_INDEXER_HEAD_DIM) * (coff * ratio);
    }
}

static void bt_kv_cache_clone(ds4_kv_cache *dst, const ds4_kv_cache *src, uint32_t ctx_size) {
    kv_cache_init(dst, ctx_size, 0);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        ds4_layer_cache *d = &dst->layer[il];
        const ds4_layer_cache *s = &src->layer[il];
        if (d->cap_raw != s->cap_raw || d->compress_ratio != s->compress_ratio ||
            d->comp_cap != s->comp_cap) {
            char err[128];
            snprintf(err, sizeof(err), "cache clone shape mismatch at layer %u", il);
            ds4_die(err);
        }
        d->n_raw = s->n_raw;
        memcpy(d->raw_kv, s->raw_kv, (size_t)s->cap_raw * DS4_N_HEAD_DIM * sizeof(float));
        if (s->compress_ratio != 0) {
            uint64_t attn_state_n, index_state_n;
            bt_layer_cache_state_sizes(s, &attn_state_n, &index_state_n);
            d->n_comp = s->n_comp;
            memcpy(d->attn_comp_kv, s->attn_comp_kv,
                   (size_t)s->comp_cap * DS4_N_HEAD_DIM * sizeof(float));
            memcpy(d->attn_state_kv, s->attn_state_kv, attn_state_n * sizeof(float));
            memcpy(d->attn_state_score, s->attn_state_score, attn_state_n * sizeof(float));
            if (s->compress_ratio == 4) {
                d->n_index_comp = s->n_index_comp;
                memcpy(d->index_comp_kv, s->index_comp_kv,
                       (size_t)s->comp_cap * DS4_N_INDEXER_HEAD_DIM * sizeof(float));
                memcpy(d->index_state_kv, s->index_state_kv, index_state_n * sizeof(float));
                memcpy(d->index_state_score, s->index_state_score, index_state_n * sizeof(float));
            }
        }
    }
}
