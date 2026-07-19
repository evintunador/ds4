/* Continuous-batching parity harness.
 *
 * Proves, with EXACT bitwise comparison, that the lane-batched CPU decode
 * driver (ds4_batch_decode.inc) matches B independent solo decodes through
 * the production CPU reference path, for EVERY batch size B=1..bmax (odd
 * lane counts included -- continuous batching runs them constantly as lanes
 * retire), across lane shuffles, on real conversation fixtures.
 *
 * Chain of evidence per run:
 *   1. determinism self-check: the same solo decode twice is bitwise stable.
 *   2. driver equivalence: the stage-decomposed driver with naive per-lane
 *      impls at B=1 reproduces forward_token_raw_swa_cpu_decode_scratch()
 *      logits bitwise, per step.
 *   3. stage lockstep: for each batch size and lane shuffle, every stage of
 *      the active impls is compared bitwise against the naive impls advanced
 *      in lockstep on cloned lane state, pinpointing the first divergence to
 *      (step, layer, stage, lane, element).
 *   4. end-to-end: final per-step logits and greedy tokens of every batched
 *      lane match that lane's solo reference.
 *   5. duplicate-content lanes: one run per batch size with every lane on
 *      the SAME fixture -- identical tokens force maximal expert collision
 *      in the grouped-by-expert MoE path (real conversations do collide by
 *      chance; this makes the worst case deterministic instead of lucky).
 *   6. logits-skip lanes: one run per batch size with a rotating subset of
 *      lanes decoding with lane->logits == NULL (including all-NULL steps
 *      at B=1), exercising the batched logits kernel's skip/remap path.
 *   7. churn: one run per batch size (B >= 2) where lanes JOIN the batch at
 *      staggered driver steps and RETIRE at staggered steps -- the
 *      continuous-batching lane lifecycle -- with the compacted active set
 *      held to the same stage lockstep + per-own-step solo-reference parity.
 *
 * Thread-count invariance: the batched kernels' bitwise claim must hold at
 * any thread count (workers own disjoint output rows; no chunk-boundary
 * reductions).  Verify it by running the harness twice: once default, once
 * with --threads 1.  The QA checklist requires both.
 *
 * Fixtures are rendered-chat text files listed in a manifest (see
 * tests/batch-fixtures/); they are tokenized and prefilled here on the CPU
 * reference path.  --state checkpoints each lane independently after its
 * prefill completes, so an interrupted long-context run resumes at the next
 * lane.  Complete legacy BPS1 state files remain readable.
 *
 * Build: make ds4_batch_parity   (CPU-only; includes ds4.c directly so the
 * static kernels are visible.)
 */

#include "../ds4.c"
#include "ds4_batch_testlib.inc"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <sys/stat.h>
#include <unistd.h>

#define BP_MAX_LANES 16

typedef struct {
    ds4_tokens tokens;      /* full prompt token ids */
    uint32_t pos0;          /* position after prefill == tokens.len */
    ds4_kv_cache cache;     /* pristine post-prefill cache (never mutated) */
    float *logits0;         /* logits after prefill (next-token dist) */
    char name[128];
} bp_snapshot;

typedef struct {
    /* Reference solo decode outputs. */
    float *logits[BP_MAX_LANES];   /* steps * n_vocab */
    int *tokens[BP_MAX_LANES];     /* greedy token per step */
} bp_reference;

typedef struct {
    const char *model_path;
    const char *fixtures_dir;
    const char *state_path;
    bool save_state;
    int steps;
    int bmax;
    int shuffles;
    int ctx;
    int max_prompt;
    int lanes_cap;
    int threads;
    uint64_t seed;
    bool bench;
    int bench_reps;
    bool deep;
    bool use_naive;   /* --impls naive: verify the harness against itself */
    bool quick;
} bp_args;

static ds4_engine *bp_engine;
static bp_args bp_arg;
static uint32_t bp_n_lanes;
static bp_snapshot bp_snap[BP_MAX_LANES];
static bp_reference bp_ref;
static int bp_failures;

/* ---------------------------------------------------------------- utils */

static void bp_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ds4_batch_parity: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(2);
}

static uint64_t bp_rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

static void bp_perm(uint32_t *idx, uint32_t n, uint64_t *rng) {
    for (uint32_t i = 0; i < n; i++) idx[i] = i;
    for (uint32_t i = n; i > 1; i--) {
        uint32_t j = (uint32_t)(bp_rng_next(rng) % i);
        uint32_t t = idx[i - 1]; idx[i - 1] = idx[j]; idx[j] = t;
    }
}

/* First differing element between two float buffers, -1 if equal. */
static int64_t bp_f32_diff_at(const float *a, const float *b, uint64_t n) {
    if (memcmp(a, b, n * sizeof(float)) == 0) return -1;
    for (uint64_t i = 0; i < n; i++) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) return (int64_t)i;
    }
    return -1;
}

/* ---------------------------------------------------------- cache cloning
 * (bt_kv_cache_clone / bt_layer_cache_state_sizes live in
 * ds4_batch_testlib.inc, shared with ds4_batch_eval.) */

/* ------------------------------------------------------------- lanes */

typedef struct {
    ds4_batch_lane lane;
    ds4_kv_cache cache;
    ds4_cpu_decode_scratch scratch;
    float *cur, *next, *logits;
    uint32_t snap_idx;
} bp_live_lane;

static void bp_live_lane_init(bp_live_lane *ll, uint32_t snap_idx) {
    const bp_snapshot *snap = &bp_snap[snap_idx];
    const uint64_t hc_dim = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    memset(ll, 0, sizeof(*ll));
    ll->snap_idx = snap_idx;
    bt_kv_cache_clone(&ll->cache, &snap->cache, (uint32_t)bp_arg.ctx);
    cpu_decode_scratch_init(&ll->scratch, (uint32_t)bp_arg.ctx);
    ll->cur = xmalloc((size_t)hc_dim * sizeof(float));
    ll->next = xmalloc((size_t)hc_dim * sizeof(float));
    ll->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    ll->lane.cache = &ll->cache;
    ll->lane.scratch = &ll->scratch;
    ll->lane.cur = ll->cur;
    ll->lane.next = ll->next;
    ll->lane.logits = ll->logits;
    ll->lane.pos = snap->pos0;
    ll->lane.token = sample_argmax(snap->logits0, DS4_N_VOCAB);
}

static void bp_live_lane_free(bp_live_lane *ll) {
    kv_cache_free(&ll->cache);
    cpu_decode_scratch_free(&ll->scratch);
    free(ll->cur);
    free(ll->next);
    free(ll->logits);
}

/* --------------------------------------------------------- fixtures */

/* Tokenize one rendered-chat fixture, truncating to max_prompt tokens by
 * keeping the first token (chat begin) plus the newest tail so the prompt
 * still ends at a generation point. */
static void bp_load_fixture(const char *path, ds4_tokens *out, char *name, size_t name_cap) {
    size_t text_len = 0;
    char *text = bt_read_file(path, &text_len);
    if (!text) bp_die("cannot read fixture %s", path);
    if (text_len == 0) bp_die("fixture %s is empty", path);

    ds4_tokens all;
    memset(&all, 0, sizeof(all));
    ds4_tokenize_rendered_chat(bp_engine, text, &all);
    free(text);
    if (all.len < 8) bp_die("fixture %s tokenized to %d tokens (too short)", path, all.len);

    memset(out, 0, sizeof(*out));
    const int maxp = bp_arg.max_prompt;
    if (all.len <= maxp) {
        ds4_tokens_copy(out, &all);
    } else {
        ds4_tokens_push(out, all.v[0]);
        for (int i = all.len - (maxp - 1); i < all.len; i++) {
            ds4_tokens_push(out, all.v[i]);
        }
    }
    ds4_tokens_free(&all);

    const char *base = strrchr(path, '/');
    snprintf(name, name_cap, "%s", base ? base + 1 : path);
}

static uint32_t bp_load_manifest(void) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/manifest.txt", bp_arg.fixtures_dir);
    size_t len = 0;
    char *text = bt_read_file(path, &len);
    if (!text) bp_die("cannot read %s (run tests/batch-fixtures/extract_fixtures.py first)", path);

    uint32_t n = 0;
    char *save = NULL;
    for (char *line = strtok_r(text, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        while (*line == ' ' || *line == '\t') line++;
        if (*line == 0 || *line == '#') continue;
        if (n >= (uint32_t)bp_arg.lanes_cap || n >= BP_MAX_LANES) break;
        char fpath[1024];
        snprintf(fpath, sizeof(fpath), "%s/%s", bp_arg.fixtures_dir, line);
        bp_load_fixture(fpath, &bp_snap[n].tokens, bp_snap[n].name, sizeof(bp_snap[n].name));
        n++;
    }
    free(text);
    if (n == 0) bp_die("manifest %s lists no fixtures", path);
    return n;
}

/* ----------------------------------------------------- prefill/state */

static void bp_prefill_lane(bp_snapshot *snap) {
    kv_cache_init(&snap->cache, (uint32_t)bp_arg.ctx, 0);
    snap->logits0 = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    const double t0 = now_sec();
    prefill_layer_major_cpu(snap->logits0, &bp_engine->model, &bp_engine->weights,
                            &snap->cache, &snap->tokens, NULL, 0.0f, 0.0f);
    snap->pos0 = (uint32_t)snap->tokens.len;
    fprintf(stderr, "  prefill %-40s %4d tok  %6.1fs\n",
            snap->name, snap->tokens.len, now_sec() - t0);
}

#define BP_STATE_MAGIC UINT32_C(0x42505331)      /* "BPS1" legacy monolith */
#define BP_LANE_STATE_MAGIC UINT32_C(0x42504c32) /* "BPL2" per-lane */

static void bp_write_u32(FILE *fp, uint32_t v) { fwrite(&v, sizeof(v), 1, fp); }
static void bp_write_u64(FILE *fp, uint64_t v) { fwrite(&v, sizeof(v), 1, fp); }
static uint32_t bp_read_u32(FILE *fp) {
    uint32_t v = 0;
    if (fread(&v, sizeof(v), 1, fp) != 1) bp_die("state file truncated");
    return v;
}
static uint64_t bp_read_u64(FILE *fp) {
    uint64_t v = 0;
    if (fread(&v, sizeof(v), 1, fp) != 1) bp_die("state file truncated");
    return v;
}
static void bp_write_f32s(FILE *fp, const float *v, uint64_t n) { fwrite(v, sizeof(float), n, fp); }
static void bp_read_f32s(FILE *fp, float *v, uint64_t n) {
    if (fread(v, sizeof(float), n, fp) != n) bp_die("state file truncated");
}

static void bp_state_write_snapshot(FILE *fp, const bp_snapshot *snap) {
    bp_write_u32(fp, (uint32_t)snap->tokens.len);
    fwrite(snap->tokens.v, sizeof(int), (size_t)snap->tokens.len, fp);
    bp_write_u32(fp, snap->pos0);
    bp_write_f32s(fp, snap->logits0, DS4_N_VOCAB);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_cache *lc = &snap->cache.layer[il];
        uint64_t attn_state_n, index_state_n;
        bt_layer_cache_state_sizes(lc, &attn_state_n, &index_state_n);
        bp_write_u32(fp, lc->n_raw);
        bp_write_f32s(fp, lc->raw_kv, (uint64_t)lc->cap_raw * DS4_N_HEAD_DIM);
        if (lc->compress_ratio != 0) {
            bp_write_u32(fp, lc->n_comp);
            bp_write_f32s(fp, lc->attn_comp_kv, (uint64_t)lc->comp_cap * DS4_N_HEAD_DIM);
            bp_write_f32s(fp, lc->attn_state_kv, attn_state_n);
            bp_write_f32s(fp, lc->attn_state_score, attn_state_n);
            if (lc->compress_ratio == 4) {
                bp_write_u32(fp, lc->n_index_comp);
                bp_write_f32s(fp, lc->index_comp_kv, (uint64_t)lc->comp_cap * DS4_N_INDEXER_HEAD_DIM);
                bp_write_f32s(fp, lc->index_state_kv, index_state_n);
                bp_write_f32s(fp, lc->index_state_score, index_state_n);
            }
        }
    }
}

/* Read a snapshot.  When fixture_tokens is true, snap already contains the
 * freshly tokenized fixture; reject a stale sidecar before allocating its KV
 * cache.  Legacy monoliths instead restore their saved token stream. */
static bool bp_state_read_snapshot(FILE *fp, bp_snapshot *snap, bool fixture_tokens) {
    const uint32_t tok_len = bp_read_u32(fp);
    if (tok_len > (uint32_t)bp_arg.ctx) bp_die("state token count %u exceeds ctx %d", tok_len, bp_arg.ctx);
    if (fixture_tokens && tok_len != (uint32_t)snap->tokens.len) return false;
    if (!fixture_tokens) memset(&snap->tokens, 0, sizeof(snap->tokens));
    for (uint32_t i = 0; i < tok_len; i++) {
        int t = 0;
        if (fread(&t, sizeof(t), 1, fp) != 1) bp_die("state file truncated");
        if (t < 0 || (uint32_t)t >= (uint32_t)DS4_N_VOCAB) bp_die("state contains invalid token %d", t);
        if (fixture_tokens) {
            if (t != snap->tokens.v[i]) return false;
        } else {
            ds4_tokens_push(&snap->tokens, t);
        }
    }
    snap->pos0 = bp_read_u32(fp);
    if (snap->pos0 != tok_len) bp_die("state position %u != token count %u", snap->pos0, tok_len);
    snap->logits0 = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    bp_read_f32s(fp, snap->logits0, DS4_N_VOCAB);
    kv_cache_init(&snap->cache, (uint32_t)bp_arg.ctx, 0);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        ds4_layer_cache *lc = &snap->cache.layer[il];
        uint64_t attn_state_n, index_state_n;
        bt_layer_cache_state_sizes(lc, &attn_state_n, &index_state_n);
        lc->n_raw = bp_read_u32(fp);
        if (lc->n_raw > lc->cap_raw || lc->n_raw > snap->pos0) bp_die("state has invalid raw row count");
        bp_read_f32s(fp, lc->raw_kv, (uint64_t)lc->cap_raw * DS4_N_HEAD_DIM);
        if (lc->compress_ratio != 0) {
            lc->n_comp = bp_read_u32(fp);
            if (lc->n_comp > lc->comp_cap) bp_die("state has invalid compressed row count");
            bp_read_f32s(fp, lc->attn_comp_kv, (uint64_t)lc->comp_cap * DS4_N_HEAD_DIM);
            bp_read_f32s(fp, lc->attn_state_kv, attn_state_n);
            bp_read_f32s(fp, lc->attn_state_score, attn_state_n);
            if (lc->compress_ratio == 4) {
                lc->n_index_comp = bp_read_u32(fp);
                if (lc->n_index_comp > lc->comp_cap) bp_die("state has invalid indexer row count");
                bp_read_f32s(fp, lc->index_comp_kv, (uint64_t)lc->comp_cap * DS4_N_INDEXER_HEAD_DIM);
                bp_read_f32s(fp, lc->index_state_kv, index_state_n);
                bp_read_f32s(fp, lc->index_state_score, index_state_n);
            }
        }
    }
    return true;
}

static bool bp_state_load_legacy(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    uint32_t magic = 0;
    if (fread(&magic, sizeof(magic), 1, fp) != 1 || magic != BP_STATE_MAGIC) {
        fclose(fp);
        bp_die("state %s has wrong magic", path);
    }
    const uint32_t ctx = bp_read_u32(fp);
    const uint32_t n_lanes = bp_read_u32(fp);
    const uint32_t n_vocab = bp_read_u32(fp);
    if (ctx != (uint32_t)bp_arg.ctx) bp_die("state ctx %u != --ctx %d (re-run --save-state)", ctx, bp_arg.ctx);
    if (n_vocab != (uint32_t)DS4_N_VOCAB) bp_die("state vocab mismatch");
    if (n_lanes == 0 || n_lanes > BP_MAX_LANES) bp_die("state lane count %u invalid", n_lanes);
    if (n_lanes < bp_n_lanes) {
        bp_die("legacy state has %u lanes but current fixtures request %u (re-run --save-state)",
               n_lanes, bp_n_lanes);
    }
    for (uint32_t l = 0; l < bp_n_lanes; l++) {
        bp_snapshot *snap = &bp_snap[l];
        if (!bp_state_read_snapshot(fp, snap, true)) {
            bp_die("legacy state lane %u does not match the current fixture tokens (re-run --save-state)", l);
        }
    }
    fclose(fp);
    fprintf(stderr, "loaded legacy prefilled state from %s (%u lanes; BPS1 has no model identity)\n",
            path, bp_n_lanes);
    return true;
}

static void bp_lane_state_path(char *out, size_t cap, const char *base, uint32_t lane) {
    const int n = snprintf(out, cap, "%s.lanes/lane-%03u.bps", base, lane);
    if (n < 0 || (size_t)n >= cap) bp_die("state path is too long");
}

static void bp_lane_state_dir(char *out, size_t cap, const char *base) {
    const int n = snprintf(out, cap, "%s.lanes", base);
    if (n < 0 || (size_t)n >= cap) bp_die("state path is too long");
}

typedef struct {
    uint64_t dev, ino, size, mtime, mtime_nsec;
} bp_model_id;

static bp_model_id bp_model_identity(void) {
    struct stat st;
    if (fstat(bp_engine->model.fd, &st) != 0) {
        bp_die("cannot stat opened model %s: %s", bp_arg.model_path, strerror(errno));
    }
    return (bp_model_id){
        .dev = (uint64_t)st.st_dev,
        .ino = (uint64_t)st.st_ino,
        .size = (uint64_t)st.st_size,
        .mtime = (uint64_t)st.st_mtime,
#ifdef __APPLE__
        .mtime_nsec = (uint64_t)st.st_mtimespec.tv_nsec,
#else
        .mtime_nsec = 0,
#endif
    };
}

static bool bp_lane_state_load(const char *base, uint32_t lane) {
    char path[1200];
    bp_lane_state_path(path, sizeof(path), base, lane);
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    const uint32_t magic = bp_read_u32(fp);
    const uint32_t ctx = bp_read_u32(fp);
    const uint32_t n_vocab = bp_read_u32(fp);
    const uint32_t n_layer = bp_read_u32(fp);
    const uint32_t saved_lane = bp_read_u32(fp);
    const uint32_t model_variant = bp_read_u32(fp);
    const bp_model_id saved_model = {
        .dev = bp_read_u64(fp),
        .ino = bp_read_u64(fp),
        .size = bp_read_u64(fp),
        .mtime = bp_read_u64(fp),
        .mtime_nsec = bp_read_u64(fp),
    };
    const bp_model_id model = bp_model_identity();
    if (magic != BP_LANE_STATE_MAGIC || ctx != (uint32_t)bp_arg.ctx ||
        n_vocab != (uint32_t)DS4_N_VOCAB || n_layer != (uint32_t)DS4_N_LAYER ||
        saved_lane != lane || model_variant != (uint32_t)DS4_MODEL_VARIANT ||
        memcmp(&saved_model, &model, sizeof(model)) != 0) {
        fclose(fp);
        fprintf(stderr, "  stale lane checkpoint %s (header mismatch); rebuilding\n", path);
        return false;
    }
    if (!bp_state_read_snapshot(fp, &bp_snap[lane], true)) {
        fclose(fp);
        fprintf(stderr, "  stale lane checkpoint %s (fixture changed); rebuilding\n", path);
        return false;
    }
    fclose(fp);
    fprintf(stderr, "  loaded checkpoint lane %u: %s\n", lane, path);
    return true;
}

static void bp_lane_state_save(const char *base, uint32_t lane) {
    char dir[1100], path[1200], tmp[1240];
    bp_lane_state_dir(dir, sizeof(dir), base);
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) bp_die("cannot create state dir %s: %s", dir, strerror(errno));
    bp_lane_state_path(path, sizeof(path), base, lane);
    const int tmp_n = snprintf(tmp, sizeof(tmp), "%s.tmp.XXXXXX", path);
    if (tmp_n < 0 || (size_t)tmp_n >= sizeof(tmp)) bp_die("state path is too long");
    const int fd = mkstemp(tmp);
    if (fd < 0) bp_die("cannot create state beside %s: %s", path, strerror(errno));
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        const int saved_errno = errno;
        close(fd);
        unlink(tmp);
        bp_die("cannot open state %s: %s", tmp, strerror(saved_errno));
    }
    bp_write_u32(fp, BP_LANE_STATE_MAGIC);
    bp_write_u32(fp, (uint32_t)bp_arg.ctx);
    bp_write_u32(fp, (uint32_t)DS4_N_VOCAB);
    bp_write_u32(fp, (uint32_t)DS4_N_LAYER);
    bp_write_u32(fp, lane);
    bp_write_u32(fp, (uint32_t)DS4_MODEL_VARIANT);
    const bp_model_id model = bp_model_identity();
    bp_write_u64(fp, model.dev);
    bp_write_u64(fp, model.ino);
    bp_write_u64(fp, model.size);
    bp_write_u64(fp, model.mtime);
    bp_write_u64(fp, model.mtime_nsec);
    bp_state_write_snapshot(fp, &bp_snap[lane]);
    bool failed = ferror(fp) != 0 || fflush(fp) != 0;
    if (!failed && fsync(fileno(fp)) != 0) failed = true;
    if (fclose(fp) != 0) failed = true;
    if (failed) {
        bp_die("cannot finish state %s: %s", tmp, strerror(errno));
    }
    if (rename(tmp, path) != 0) bp_die("cannot publish state %s: %s", path, strerror(errno));
    const int dirfd = open(dir, O_RDONLY);
    const int dir_sync_rc = dirfd >= 0 ? fsync(dirfd) : -1;
    const int dir_sync_errno = errno;
    if (dirfd < 0 || (dir_sync_rc != 0 && dir_sync_errno != EINVAL && dir_sync_errno != ENOTSUP)) {
        const int saved_errno = dir_sync_errno;
        if (dirfd >= 0) close(dirfd);
        bp_die("cannot sync state dir %s: %s", dir, strerror(saved_errno));
    }
    close(dirfd);
    fprintf(stderr, "  saved checkpoint lane %u: %s\n", lane, path);
}

/* ------------------------------------------------- solo references */

static void bp_run_solo_reference(void) {
    const int steps = bp_arg.steps;
    for (uint32_t l = 0; l < bp_n_lanes; l++) {
        bp_snapshot *snap = &bp_snap[l];
        bp_ref.logits[l] = xmalloc((size_t)steps * DS4_N_VOCAB * sizeof(float));
        bp_ref.tokens[l] = xmalloc((size_t)steps * sizeof(int));

        ds4_kv_cache cache;
        bt_kv_cache_clone(&cache, &snap->cache, (uint32_t)bp_arg.ctx);
        ds4_cpu_decode_scratch scratch;
        cpu_decode_scratch_init(&scratch, (uint32_t)bp_arg.ctx);
        float *logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));

        int token = sample_argmax(snap->logits0, DS4_N_VOCAB);
        uint32_t pos = snap->pos0;
        const double t0 = now_sec();
        for (int s = 0; s < steps; s++) {
            bp_ref.tokens[l][s] = token;
            forward_token_raw_swa_cpu_decode_scratch(logits, &bp_engine->model,
                                                     &bp_engine->weights, &cache,
                                                     token, pos, NULL, 0.0f, 0.0f,
                                                     &scratch);
            memcpy(bp_ref.logits[l] + (size_t)s * DS4_N_VOCAB, logits,
                   (size_t)DS4_N_VOCAB * sizeof(float));
            token = sample_argmax(logits, DS4_N_VOCAB);
            pos++;
        }
        fprintf(stderr, "  solo ref %-38s %d steps  %5.1fs\n",
                snap->name, steps, now_sec() - t0);

        free(logits);
        cpu_decode_scratch_free(&scratch);
        kv_cache_free(&cache);
    }
}

static bool bp_selfcheck_determinism(void) {
    /* Repeat lane 0's solo decode and require bitwise-identical logits. */
    bp_snapshot *snap = &bp_snap[0];
    ds4_kv_cache cache;
    bt_kv_cache_clone(&cache, &snap->cache, (uint32_t)bp_arg.ctx);
    ds4_cpu_decode_scratch scratch;
    cpu_decode_scratch_init(&scratch, (uint32_t)bp_arg.ctx);
    float *logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));

    bool ok = true;
    int token = sample_argmax(snap->logits0, DS4_N_VOCAB);
    uint32_t pos = snap->pos0;
    for (int s = 0; s < bp_arg.steps && ok; s++) {
        forward_token_raw_swa_cpu_decode_scratch(logits, &bp_engine->model,
                                                 &bp_engine->weights, &cache,
                                                 token, pos, NULL, 0.0f, 0.0f,
                                                 &scratch);
        const int64_t d = bp_f32_diff_at(logits, bp_ref.logits[0] + (size_t)s * DS4_N_VOCAB,
                                         DS4_N_VOCAB);
        if (d >= 0) {
            fprintf(stderr, "FAIL determinism: repeat solo decode diverged at step %d elem %" PRId64 "\n",
                    s, d);
            ok = false;
        }
        token = sample_argmax(logits, DS4_N_VOCAB);
        pos++;
    }
    free(logits);
    cpu_decode_scratch_free(&scratch);
    kv_cache_free(&cache);
    if (ok) fprintf(stderr, "PASS determinism self-check\n");
    return ok;
}

/* -------------------------------------------- lockstep verification */

typedef struct {
    bp_live_lane **ref;     /* naive lanes advanced in lockstep; a pointer
                             * array so churn runs can remap which reference
                             * lane sits behind each compacted batch slot */
    ds4_batch_driver ref_drv;
    bool failed;
    int step;
    uint32_t n;
} bp_lockstep;

static bool bp_cmp_f32(bp_lockstep *ls, ds4_bstage stage, uint32_t il, uint32_t lane_idx,
                       const char *what, const float *test, const float *ref, uint64_t n) {
    const int64_t d = bp_f32_diff_at(test, ref, n);
    if (d < 0) return true;
    uint32_t t_bits, r_bits;
    memcpy(&t_bits, &test[d], 4);
    memcpy(&r_bits, &ref[d], 4);
    fprintf(stderr,
            "FAIL parity: step %d layer %u stage %s lane %u buffer %s elem %" PRId64
            ": got %.9g (0x%08x) want %.9g (0x%08x)\n",
            ls->step, il, ds4_bstage_names[stage], lane_idx, what, d,
            (double)test[d], t_bits, (double)ref[d], r_bits);
    ls->failed = true;
    return false;
}

static bool bp_cmp_u32(bp_lockstep *ls, ds4_bstage stage, uint32_t il, uint32_t lane_idx,
                       const char *what, uint32_t test, uint32_t ref) {
    if (test == ref) return true;
    fprintf(stderr, "FAIL parity: step %d layer %u stage %s lane %u %s: got %u want %u\n",
            ls->step, il, ds4_bstage_names[stage], lane_idx, what, test, ref);
    ls->failed = true;
    return false;
}

static void bp_compare_stage(bp_lockstep *ls, ds4_bstage stage, uint32_t il,
                             ds4_batch_lane *lanes, uint32_t n) {
    const uint64_t hc_dim = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    const uint64_t q_dim = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    for (uint32_t b = 0; b < n && !ls->failed; b++) {
        ds4_batch_lane *t = &lanes[b];
        ds4_batch_lane *r = &ls->ref[b]->lane;
        ds4_cpu_decode_scratch *ts = t->scratch, *rs = r->scratch;
        ds4_layer_cache *tc = &t->cache->layer[il], *rc = &ls->ref[b]->cache.layer[il];
        switch (stage) {
        case DS4_BSTAGE_EMBED:
            bp_cmp_f32(ls, stage, il, b, "cur", t->cur, r->cur, hc_dim);
            break;
        case DS4_BSTAGE_ATTN_HC_PRE:
            bp_cmp_f32(ls, stage, il, b, "attn_residual", ts->attn_residual, rs->attn_residual, hc_dim);
            bp_cmp_f32(ls, stage, il, b, "attn_cur", ts->attn_cur, rs->attn_cur, DS4_N_EMBD);
            bp_cmp_f32(ls, stage, il, b, "attn_post", t->attn_post, r->attn_post, DS4_N_HC);
            bp_cmp_f32(ls, stage, il, b, "attn_comb", t->attn_comb, r->attn_comb,
                       (uint64_t)DS4_N_HC * DS4_N_HC);
            break;
        case DS4_BSTAGE_ATTN_NORM:
            bp_cmp_f32(ls, stage, il, b, "attn_norm", ts->attn_norm, rs->attn_norm, DS4_N_EMBD);
            break;
        case DS4_BSTAGE_Q_PROJ:
            bp_cmp_f32(ls, stage, il, b, "q", ts->q, rs->q, q_dim);
            bp_cmp_f32(ls, stage, il, b, "qr_norm", ts->qr_norm, rs->qr_norm, DS4_N_LORA_Q);
            break;
        case DS4_BSTAGE_KV_PROJ:
            bp_cmp_f32(ls, stage, il, b, "kv", ts->kv, rs->kv, DS4_N_HEAD_DIM);
            break;
        case DS4_BSTAGE_ROPE_KV_PUSH:
            bp_cmp_f32(ls, stage, il, b, "q_roped", ts->q, rs->q, q_dim);
            bp_cmp_f32(ls, stage, il, b, "kv_roped", ts->kv, rs->kv, DS4_N_HEAD_DIM);
            bp_cmp_u32(ls, stage, il, b, "n_raw", tc->n_raw, rc->n_raw);
            if (!ls->failed) {
                const uint64_t rows = bp_arg.deep ? tc->n_raw : (tc->n_raw ? 1 : 0);
                const uint64_t first = tc->n_raw - rows;
                bp_cmp_f32(ls, stage, il, b, "raw_kv",
                           tc->raw_kv + first * DS4_N_HEAD_DIM,
                           rc->raw_kv + first * DS4_N_HEAD_DIM,
                           rows * DS4_N_HEAD_DIM);
            }
            break;
        case DS4_BSTAGE_COMPRESSORS:
            if (tc->compress_ratio != 0) {
                uint64_t attn_state_n, index_state_n;
                bt_layer_cache_state_sizes(tc, &attn_state_n, &index_state_n);
                bp_cmp_u32(ls, stage, il, b, "n_comp", tc->n_comp, rc->n_comp);
                if (!ls->failed && tc->n_comp) {
                    const uint64_t rows = bp_arg.deep ? tc->n_comp : 1;
                    const uint64_t first = tc->n_comp - rows;
                    bp_cmp_f32(ls, stage, il, b, "attn_comp_kv",
                               tc->attn_comp_kv + first * DS4_N_HEAD_DIM,
                               rc->attn_comp_kv + first * DS4_N_HEAD_DIM,
                               rows * DS4_N_HEAD_DIM);
                }
                bp_cmp_f32(ls, stage, il, b, "attn_state_kv", tc->attn_state_kv, rc->attn_state_kv, attn_state_n);
                bp_cmp_f32(ls, stage, il, b, "attn_state_score", tc->attn_state_score, rc->attn_state_score, attn_state_n);
                if (tc->compress_ratio == 4) {
                    bp_cmp_u32(ls, stage, il, b, "n_index_comp", tc->n_index_comp, rc->n_index_comp);
                    bp_cmp_f32(ls, stage, il, b, "index_state_kv", tc->index_state_kv, rc->index_state_kv, index_state_n);
                    bp_cmp_f32(ls, stage, il, b, "index_state_score", tc->index_state_score, rc->index_state_score, index_state_n);
                    if (!ls->failed && tc->n_index_comp) {
                        const uint64_t rows = bp_arg.deep ? tc->n_index_comp : 1;
                        const uint64_t first = tc->n_index_comp - rows;
                        bp_cmp_f32(ls, stage, il, b, "index_comp_kv",
                                   tc->index_comp_kv + first * DS4_N_INDEXER_HEAD_DIM,
                                   rc->index_comp_kv + first * DS4_N_INDEXER_HEAD_DIM,
                                   rows * DS4_N_INDEXER_HEAD_DIM);
                    }
                }
            }
            break;
        case DS4_BSTAGE_INDEXER:
            if ((t->comp_allowed == NULL) != (r->comp_allowed == NULL)) {
                fprintf(stderr, "FAIL parity: step %d layer %u stage %s lane %u comp_allowed nullness\n",
                        ls->step, il, ds4_bstage_names[stage], b);
                ls->failed = true;
            } else if (t->comp_allowed &&
                       memcmp(t->comp_allowed, r->comp_allowed, tc->n_comp * sizeof(bool)) != 0) {
                fprintf(stderr, "FAIL parity: step %d layer %u stage %s lane %u comp_allowed mask\n",
                        ls->step, il, ds4_bstage_names[stage], b);
                ls->failed = true;
            }
            break;
        case DS4_BSTAGE_ATTN_ROWS:
            bp_cmp_f32(ls, stage, il, b, "heads", ts->heads, rs->heads, q_dim);
            break;
        case DS4_BSTAGE_ATTN_OUT:
            bp_cmp_f32(ls, stage, il, b, "heads_invrope", ts->heads, rs->heads, q_dim);
            bp_cmp_f32(ls, stage, il, b, "attn_out", ts->attn_out, rs->attn_out, DS4_N_EMBD);
            bp_cmp_f32(ls, stage, il, b, "after_attn_hc", ts->after_attn_hc, rs->after_attn_hc, hc_dim);
            break;
        case DS4_BSTAGE_FFN_HC_PRE_NORM:
            bp_cmp_f32(ls, stage, il, b, "ffn_cur", ts->ffn_cur, rs->ffn_cur, DS4_N_EMBD);
            bp_cmp_f32(ls, stage, il, b, "ffn_norm", ts->ffn_norm, rs->ffn_norm, DS4_N_EMBD);
            bp_cmp_f32(ls, stage, il, b, "ffn_post", t->ffn_post, r->ffn_post, DS4_N_HC);
            bp_cmp_f32(ls, stage, il, b, "ffn_comb", t->ffn_comb, r->ffn_comb,
                       (uint64_t)DS4_N_HC * DS4_N_HC);
            break;
        case DS4_BSTAGE_MOE_ROUTED:
            bp_cmp_f32(ls, stage, il, b, "ffn_moe", ts->ffn_moe, rs->ffn_moe, DS4_N_EMBD);
            break;
        case DS4_BSTAGE_FFN_SHARED:
            bp_cmp_f32(ls, stage, il, b, "ffn_shared", ts->ffn_shared, rs->ffn_shared, DS4_N_EMBD);
            break;
        case DS4_BSTAGE_FFN_POST:
            bp_cmp_f32(ls, stage, il, b, "next", t->next, r->next, hc_dim);
            break;
        case DS4_BSTAGE_LOGITS:
            if ((t->logits == NULL) != (r->logits == NULL)) {
                fprintf(stderr, "FAIL parity: step %d layer %u stage %s lane %u logits nullness\n",
                        ls->step, il, ds4_bstage_names[stage], b);
                ls->failed = true;
            } else if (t->logits) {
                bp_cmp_f32(ls, stage, il, b, "logits", t->logits, r->logits, DS4_N_VOCAB);
            }
            break;
        default:
            break;
        }
    }
}

static void bp_lockstep_hook(void *ud, ds4_bstage stage, uint32_t il,
                             ds4_batch_lane *lanes, uint32_t n) {
    bp_lockstep *ls = ud;
    if (ls->failed) return;
    /* Advance the naive reference lanes through the same stage... */
    ds4_batch_lane ref_lanes[BP_MAX_LANES];
    for (uint32_t b = 0; b < n; b++) ref_lanes[b] = ls->ref[b]->lane;
    const ds4_layer_weights *layer =
        (stage == DS4_BSTAGE_EMBED || stage == DS4_BSTAGE_LOGITS)
            ? NULL : &bp_engine->weights.layer[il];
    ls->ref_drv.impls.fn[stage](&ls->ref_drv, &bp_engine->model, &bp_engine->weights,
                                layer, il, ref_lanes, n);
    for (uint32_t b = 0; b < n; b++) ls->ref[b]->lane = ref_lanes[b];
    /* ...then require the active impls to have produced identical bits. */
    bp_compare_stage(ls, stage, il, lanes, n);
    /* Mirror the driver's post-FFN cur/next swap on the reference lanes. */
    if (stage == DS4_BSTAGE_FFN_POST) {
        for (uint32_t b = 0; b < n; b++) {
            float *tmp = ls->ref[b]->lane.cur;
            ls->ref[b]->lane.cur = ls->ref[b]->lane.next;
            ls->ref[b]->lane.next = tmp;
        }
    }
}

/* ------------------------------------------------------ batched runs */

/* Run `steps` batched decode steps over the lanes named by perm[0..B-1],
 * with stage lockstep against the naive impls, then verify end-to-end
 * logits/tokens against the solo references.  Returns true on parity.
 *
 * skip_logits: lane b decodes step s with lane->logits == NULL when
 * (s + b) is odd -- a rotating subset, hitting the all-NULL case at B=1 --
 * exercising the batched logits kernel's skip/remap path.  A skipped lane's
 * next token comes from its solo reference (bitwise parity means greedy
 * sampling would have produced exactly that token). */
static bool bp_run_batched(const uint32_t *perm, uint32_t B, bool lockstep, bool skip_logits) {
    ds4_batch_impls active = bp_arg.use_naive ? ds4_batch_impls_naive() : ds4_batch_impls_best();

    bp_live_lane test[BP_MAX_LANES];
    bp_live_lane ref[BP_MAX_LANES];
    bp_live_lane *refp[BP_MAX_LANES];
    ds4_batch_lane lanes[BP_MAX_LANES];
    for (uint32_t b = 0; b < B; b++) {
        bp_live_lane_init(&test[b], perm[b]);
        if (lockstep) bp_live_lane_init(&ref[b], perm[b]);
        lanes[b] = test[b].lane;
        refp[b] = &ref[b];
    }

    bp_lockstep ls;
    memset(&ls, 0, sizeof(ls));
    ls.ref = refp;
    ls.ref_drv.impls = ds4_batch_impls_naive();
    ls.n = B;

    ds4_batch_driver drv;
    memset(&drv, 0, sizeof(drv));
    drv.impls = active;
    if (lockstep) {
        drv.hook = bp_lockstep_hook;
        drv.hook_ud = &ls;
    }

    bool ok = true;
    for (int s = 0; s < bp_arg.steps && ok; s++) {
        ls.step = s;
        if (skip_logits) {
            for (uint32_t b = 0; b < B; b++) {
                const bool skip = ((uint32_t)s + b) % 2 != 0;
                lanes[b].logits = skip ? NULL : test[b].logits;
                if (lockstep) ref[b].lane.logits = skip ? NULL : ref[b].logits;
            }
        }
        ds4_batch_decode_step(&drv, &bp_engine->model, &bp_engine->weights, lanes, B);
        if (ls.failed) { ok = false; break; }
        for (uint32_t b = 0; b < B; b++) {
            const uint32_t l = perm[b];
            if (lanes[b].token != bp_ref.tokens[l][s]) {
                fprintf(stderr, "FAIL e2e: step %d lane %u (fixture %s) token %d want %d\n",
                        s, b, bp_snap[l].name, lanes[b].token, bp_ref.tokens[l][s]);
                ok = false;
            }
            if (lanes[b].logits) {
                const int64_t d = bp_f32_diff_at(lanes[b].logits,
                                                 bp_ref.logits[l] + (size_t)s * DS4_N_VOCAB,
                                                 DS4_N_VOCAB);
                if (d >= 0) {
                    fprintf(stderr, "FAIL e2e: step %d lane %u (fixture %s) logits elem %" PRId64 "\n",
                            s, b, bp_snap[l].name, d);
                    ok = false;
                }
                lanes[b].token = sample_argmax(lanes[b].logits, DS4_N_VOCAB);
            } else if (s + 1 < bp_arg.steps) {
                lanes[b].token = bp_ref.tokens[l][s + 1];
            }
            lanes[b].pos++;
            if (lockstep) {
                ref[b].lane.token = lanes[b].token;
                ref[b].lane.pos = lanes[b].pos;
            }
        }
    }

    ds4_batch_driver_free_scratch(&drv);
    ds4_batch_driver_free_scratch(&ls.ref_drv);
    for (uint32_t b = 0; b < B; b++) {
        bp_live_lane_free(&test[b]);
        if (lockstep) bp_live_lane_free(&ref[b]);
    }
    return ok;
}

/* Mid-flight lane churn: lanes join the batch at staggered driver steps and
 * retire at staggered steps -- THE continuous-batching lane lifecycle -- with
 * the compacted active set held to full stage lockstep + e2e parity every
 * step.  Lane b joins at driver step (b % 2); every lane runs bp_arg.steps
 * own decode steps except lanes with b % 3 == 2, which retire one step early
 * (when steps > 1), so for B >= 2 the active lane count and the slot ->
 * lane mapping change across driver steps.  Each lane's own step os is
 * compared against its solo reference at step os: a lane that joins late is
 * just a solo decode that starts late, so parity must be unaffected. */
static bool bp_run_churn(const uint32_t *perm, uint32_t B) {
    ds4_batch_impls active = bp_arg.use_naive ? ds4_batch_impls_naive() : ds4_batch_impls_best();

    bp_live_lane test[BP_MAX_LANES];
    bp_live_lane ref[BP_MAX_LANES];
    bp_live_lane *refp[BP_MAX_LANES];
    uint32_t join[BP_MAX_LANES], own[BP_MAX_LANES];
    uint32_t total_steps = 0;
    for (uint32_t b = 0; b < B; b++) {
        bp_live_lane_init(&test[b], perm[b]);
        bp_live_lane_init(&ref[b], perm[b]);
        join[b] = b % 2;
        own[b] = (uint32_t)bp_arg.steps;
        if (bp_arg.steps > 1 && b % 3 == 2) own[b]--;
        if (join[b] + own[b] > total_steps) total_steps = join[b] + own[b];
    }

    bp_lockstep ls;
    memset(&ls, 0, sizeof(ls));
    ls.ref = refp;
    ls.ref_drv.impls = ds4_batch_impls_naive();

    ds4_batch_driver drv;
    memset(&drv, 0, sizeof(drv));
    drv.impls = active;
    drv.hook = bp_lockstep_hook;
    drv.hook_ud = &ls;

    bool ok = true;
    for (uint32_t s = 0; s < total_steps && ok; s++) {
        ds4_batch_lane lanes[BP_MAX_LANES];
        uint32_t idx[BP_MAX_LANES];
        uint32_t n_active = 0;
        for (uint32_t b = 0; b < B; b++) {
            if (s < join[b] || s >= join[b] + own[b]) continue;
            lanes[n_active] = test[b].lane;
            refp[n_active] = &ref[b];
            idx[n_active] = b;
            n_active++;
        }
        if (n_active == 0) continue;
        ls.step = (int)s;
        ls.n = n_active;
        ds4_batch_decode_step(&drv, &bp_engine->model, &bp_engine->weights, lanes, n_active);
        if (ls.failed) { ok = false; break; }
        for (uint32_t i = 0; i < n_active; i++) {
            const uint32_t b = idx[i];
            const uint32_t l = perm[b];
            const uint32_t os = s - join[b];
            test[b].lane = lanes[i]; /* keep the driver's cur/next swap */
            if (lanes[i].token != bp_ref.tokens[l][os]) {
                fprintf(stderr, "FAIL churn: step %u lane %u own-step %u (fixture %s) token %d want %d\n",
                        s, b, os, bp_snap[l].name, lanes[i].token, bp_ref.tokens[l][os]);
                ok = false;
            }
            const int64_t d = bp_f32_diff_at(lanes[i].logits,
                                             bp_ref.logits[l] + (size_t)os * DS4_N_VOCAB,
                                             DS4_N_VOCAB);
            if (d >= 0) {
                fprintf(stderr, "FAIL churn: step %u lane %u own-step %u (fixture %s) logits elem %" PRId64 "\n",
                        s, b, os, bp_snap[l].name, d);
                ok = false;
            }
            test[b].lane.token = sample_argmax(test[b].lane.logits, DS4_N_VOCAB);
            test[b].lane.pos++;
            ref[b].lane.token = test[b].lane.token;
            ref[b].lane.pos = test[b].lane.pos;
        }
    }

    ds4_batch_driver_free_scratch(&drv);
    ds4_batch_driver_free_scratch(&ls.ref_drv);
    for (uint32_t b = 0; b < B; b++) {
        bp_live_lane_free(&test[b]);
        bp_live_lane_free(&ref[b]);
    }
    return ok;
}

/* Driver equivalence: naive impls at B=1 must reproduce the production
 * forward_token path bitwise for every lane. */
static bool bp_check_driver_equivalence(void) {
    bool ok = true;
    const bool saved = bp_arg.use_naive;
    bp_arg.use_naive = true;
    for (uint32_t l = 0; l < bp_n_lanes && ok; l++) {
        uint32_t perm[1] = { l };
        ok = bp_run_batched(perm, 1, false, false);
    }
    bp_arg.use_naive = saved;
    fprintf(stderr, "%s driver equivalence (naive B=1 vs production path, %u lanes)\n",
            ok ? "PASS" : "FAIL", bp_n_lanes);
    return ok;
}

/* -------------------------------------------------------------- bench */

static void bp_bench(void) {
    static const uint32_t bs[] = { 1, 2, 4, 8 };
    fprintf(stderr, "\nbench: %d steps x %d reps, per-stage seconds (naive vs best)\n",
            bp_arg.steps, bp_arg.bench_reps);
    for (size_t bi = 0; bi < sizeof(bs) / sizeof(bs[0]); bi++) {
        const uint32_t B = bs[bi] <= bp_n_lanes ? bs[bi] : bp_n_lanes;
        if (B != bs[bi]) continue;
        double naive_sec[DS4_BSTAGE_COUNT] = { 0 };
        double best_sec[DS4_BSTAGE_COUNT] = { 0 };
        for (int mode = 0; mode < 2; mode++) {
            double *acc = mode == 0 ? naive_sec : best_sec;
            for (int rep = 0; rep < bp_arg.bench_reps; rep++) {
                bp_live_lane live[BP_MAX_LANES];
                ds4_batch_lane lanes[BP_MAX_LANES];
                for (uint32_t b = 0; b < B; b++) {
                    bp_live_lane_init(&live[b], b % bp_n_lanes);
                    lanes[b] = live[b].lane;
                }
                ds4_batch_driver drv;
                memset(&drv, 0, sizeof(drv));
                drv.impls = mode == 0 ? ds4_batch_impls_naive() : ds4_batch_impls_best();
                drv.bench_stage_sec = acc;
                for (int s = 0; s < bp_arg.steps; s++) {
                    ds4_batch_decode_step(&drv, &bp_engine->model, &bp_engine->weights, lanes, B);
                    for (uint32_t b = 0; b < B; b++) {
                        lanes[b].token = sample_argmax(lanes[b].logits, DS4_N_VOCAB);
                        lanes[b].pos++;
                    }
                }
                ds4_batch_driver_free_scratch(&drv);
                for (uint32_t b = 0; b < B; b++) bp_live_lane_free(&live[b]);
            }
        }
        double naive_total = 0, best_total = 0;
        fprintf(stderr, "\nB=%u  %-16s %10s %10s %8s\n", B, "stage", "naive", "best", "speedup");
        for (int st = 0; st < DS4_BSTAGE_COUNT; st++) {
            naive_total += naive_sec[st];
            best_total += best_sec[st];
            fprintf(stderr, "      %-16s %9.3fs %9.3fs %7.2fx\n",
                    ds4_bstage_names[st], naive_sec[st], best_sec[st],
                    best_sec[st] > 0 ? naive_sec[st] / best_sec[st] : 0.0);
        }
        const double tokens = (double)bp_arg.steps * bp_arg.bench_reps * B;
        fprintf(stderr, "      %-16s %9.3fs %9.3fs %7.2fx   (%.2f vs %.2f tok/s)\n",
                "TOTAL", naive_total, best_total,
                best_total > 0 ? naive_total / best_total : 0.0,
                naive_total > 0 ? tokens / naive_total : 0.0,
                best_total > 0 ? tokens / best_total : 0.0);
    }
}

/* --------------------------------------------------------------- main */

static void bp_usage(void) {
    fprintf(stderr,
        "usage: ds4_batch_parity [options]\n"
        "  --model PATH       gguf path (default: $DS4_TEST_MODEL or ds4flash.gguf)\n"
        "  --fixtures DIR     fixture dir with manifest.txt (default tests/batch-fixtures/lanes)\n"
        "  --state FILE       prefilled state base; each lane resumes from FILE.lanes/\n"
        "                     (complete legacy BPS1 FILE remains readable)\n"
        "  --save-state       force re-prefill and atomically overwrite lane checkpoints\n"
        "  --lanes N          cap fixture lanes (default %d)\n"
        "  --steps N          decode steps per run (default 4)\n"
        "  --bmax N           max batch size; every B=1..N is tested (default 8)\n"
        "  --shuffles N       lane shuffles per batch size (default 2)\n"
        "  --ctx N            per-lane context (default 512)\n"
        "  --max-prompt N     truncate fixture prompts to N tokens (default 320)\n"
        "  --threads N        engine threads (default auto)\n"
        "  --impls naive|best stage implementations under test (default best)\n"
        "  --seed N           shuffle seed (default 42)\n"
        "  --deep             compare full KV history each stage, not just the tail\n"
        "  --quick            lanes<=4, steps<=2, bmax<=4, 1 shuffle\n"
        "  --bench            run the naive-vs-best stage timing sweep\n"
        "  --bench-reps N     bench repetitions (default 3)\n",
        BP_MAX_LANES);
}

int main(int argc, char **argv) {
    memset(&bp_arg, 0, sizeof(bp_arg));
    bp_arg.model_path = getenv("DS4_TEST_MODEL");
    if (!bp_arg.model_path || !bp_arg.model_path[0]) bp_arg.model_path = "ds4flash.gguf";
    bp_arg.fixtures_dir = "tests/batch-fixtures/lanes";
    bp_arg.steps = 4;
    bp_arg.bmax = 8;
    bp_arg.shuffles = 2;
    bp_arg.ctx = 512;
    bp_arg.max_prompt = 320;
    bp_arg.lanes_cap = BP_MAX_LANES;
    bp_arg.seed = 42;
    bp_arg.bench_reps = 3;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const bool more = i + 1 < argc;
        if (!strcmp(a, "--model") && more) bp_arg.model_path = argv[++i];
        else if (!strcmp(a, "--fixtures") && more) bp_arg.fixtures_dir = argv[++i];
        else if (!strcmp(a, "--state") && more) bp_arg.state_path = argv[++i];
        else if (!strcmp(a, "--save-state")) bp_arg.save_state = true;
        else if (!strcmp(a, "--lanes") && more) bp_arg.lanes_cap = atoi(argv[++i]);
        else if (!strcmp(a, "--steps") && more) bp_arg.steps = atoi(argv[++i]);
        else if (!strcmp(a, "--bmax") && more) bp_arg.bmax = atoi(argv[++i]);
        else if (!strcmp(a, "--shuffles") && more) bp_arg.shuffles = atoi(argv[++i]);
        else if (!strcmp(a, "--ctx") && more) bp_arg.ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--max-prompt") && more) bp_arg.max_prompt = atoi(argv[++i]);
        else if (!strcmp(a, "--threads") && more) bp_arg.threads = atoi(argv[++i]);
        else if (!strcmp(a, "--seed") && more) bp_arg.seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(a, "--impls") && more) bp_arg.use_naive = !strcmp(argv[++i], "naive");
        else if (!strcmp(a, "--deep")) bp_arg.deep = true;
        else if (!strcmp(a, "--quick")) bp_arg.quick = true;
        else if (!strcmp(a, "--bench")) bp_arg.bench = true;
        else if (!strcmp(a, "--bench-reps") && more) bp_arg.bench_reps = atoi(argv[++i]);
        else { bp_usage(); return 2; }
    }
    if (bp_arg.quick) {
        if (bp_arg.lanes_cap > 4) bp_arg.lanes_cap = 4;
        if (bp_arg.steps > 2) bp_arg.steps = 2;
        if (bp_arg.bmax > 4) bp_arg.bmax = 4;
        bp_arg.shuffles = 1;
    }
    if (bp_arg.lanes_cap < 1 || bp_arg.lanes_cap > BP_MAX_LANES ||
        bp_arg.steps < 1 || bp_arg.bmax < 1 || bp_arg.max_prompt < 8 ||
        bp_arg.ctx < bp_arg.max_prompt + bp_arg.steps + 1) {
        bp_usage();
        return 2;
    }

    /* Never contend with a live ds4-server for the intentional single-instance
     * lock; the harness has its own lock scope. */
    setenv("DS4_LOCK_FILE", "/tmp/ds4_batch_parity.lock", 0);

    ds4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = bp_arg.model_path;
    opt.backend = DS4_BACKEND_CPU;
    opt.power_percent = 100;
    opt.n_threads = bp_arg.threads;
    fprintf(stderr, "opening %s (CPU backend)...\n", bp_arg.model_path);
    if (ds4_engine_open(&bp_engine, &opt) != 0 || !bp_engine) {
        bp_die("engine open failed for %s", bp_arg.model_path);
    }

    bp_n_lanes = bp_load_manifest();
    bool have_state = false;
    if (bp_arg.state_path && !bp_arg.save_state) {
        /* Once any sharded run has started, its independently resumable lanes
         * are authoritative.  A leftover BPS1 base must not shadow refreshed
         * shards after --save-state or a fixture change. */
        char lane_dir[1100];
        struct stat lane_st;
        bp_lane_state_dir(lane_dir, sizeof(lane_dir), bp_arg.state_path);
        const bool have_lane_dir = stat(lane_dir, &lane_st) == 0 && S_ISDIR(lane_st.st_mode);
        if (!have_lane_dir) have_state = bp_state_load_legacy(bp_arg.state_path);
    }
    if (!have_state) {
        fprintf(stderr, "loading/prefilling %u lanes (ctx %d, <=%d prompt tokens each)...\n",
                bp_n_lanes, bp_arg.ctx, bp_arg.max_prompt);
        for (uint32_t l = 0; l < bp_n_lanes; l++) {
            const bool loaded = bp_arg.state_path && !bp_arg.save_state &&
                                bp_lane_state_load(bp_arg.state_path, l);
            if (loaded) continue;
            bp_prefill_lane(&bp_snap[l]);
            /* Publish immediately: a stop during the next multi-hour lane
             * preserves every completed lane and leaves only a .tmp file. */
            if (bp_arg.state_path) bp_lane_state_save(bp_arg.state_path, l);
        }
    }
    if ((uint32_t)bp_arg.bmax > bp_n_lanes) bp_arg.bmax = (int)bp_n_lanes;

    fprintf(stderr, "solo references (%d steps per lane)...\n", bp_arg.steps);
    bp_run_solo_reference();

    if (!bp_selfcheck_determinism()) bp_failures++;
    if (!bp_check_driver_equivalence()) bp_failures++;

    uint64_t rng = bp_arg.seed ? bp_arg.seed : 1;
    for (uint32_t B = 1; B <= (uint32_t)bp_arg.bmax; B++) {
        for (int sh = 0; sh < bp_arg.shuffles; sh++) {
            uint32_t perm[BP_MAX_LANES];
            bp_perm(perm, bp_n_lanes, &rng);
            const double t0 = now_sec();
            const bool ok = bp_run_batched(perm, B, true, false);
            fprintf(stderr, "%s parity B=%u shuffle %d (lanes:", ok ? "PASS" : "FAIL", B, sh);
            for (uint32_t b = 0; b < B; b++) fprintf(stderr, " %u", perm[b]);
            fprintf(stderr, ")  %.1fs\n", now_sec() - t0);
            if (!ok) bp_failures++;
        }
        {
            /* Duplicate-content lanes: every lane on the same fixture ->
             * identical tokens, maximal MoE expert collision. */
            uint32_t dup[BP_MAX_LANES];
            const uint32_t idx = (uint32_t)(bp_rng_next(&rng) % bp_n_lanes);
            for (uint32_t b = 0; b < B; b++) dup[b] = idx;
            const double t0 = now_sec();
            const bool ok = bp_run_batched(dup, B, true, false);
            fprintf(stderr, "%s parity B=%u dup (fixture %u x%u)  %.1fs\n",
                    ok ? "PASS" : "FAIL", B, idx, B, now_sec() - t0);
            if (!ok) bp_failures++;
        }
        {
            /* Logits-skip lanes: rotating NULL-logits subset. */
            uint32_t perm[BP_MAX_LANES];
            bp_perm(perm, bp_n_lanes, &rng);
            const double t0 = now_sec();
            const bool ok = bp_run_batched(perm, B, true, true);
            fprintf(stderr, "%s parity B=%u logits-skip  %.1fs\n",
                    ok ? "PASS" : "FAIL", B, now_sec() - t0);
            if (!ok) bp_failures++;
        }
        if (B >= 2) {
            /* Mid-flight join/retire with a changing active lane set. */
            uint32_t perm[BP_MAX_LANES];
            bp_perm(perm, bp_n_lanes, &rng);
            const double t0 = now_sec();
            const bool ok = bp_run_churn(perm, B);
            fprintf(stderr, "%s parity B=%u churn (join/retire)  %.1fs\n",
                    ok ? "PASS" : "FAIL", B, now_sec() - t0);
            if (!ok) bp_failures++;
        }
    }

    if (bp_arg.bench) bp_bench();

    if (bp_failures == 0) {
        fprintf(stderr, "\nALL PARITY CHECKS PASSED (%u lanes, steps %d, bmax %d, impls %s)\n",
                bp_n_lanes, bp_arg.steps, bp_arg.bmax, bp_arg.use_naive ? "naive" : "best");
        return 0;
    }
    fprintf(stderr, "\n%d PARITY CHECK(S) FAILED\n", bp_failures);
    return 1;
}
