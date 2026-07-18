/* Three-way downstream benchmark smoke test for lane-batched CPU decode.
 *
 * Runs a fixed 10-question multiple-choice subset (copied verbatim from
 * ds4_eval.c's audited embedded set -- ids kept so the copies can be
 * re-synced; GPQA is CC BY 4.0, SuperGPQA is ODC-BY) through THREE decode
 * configurations:
 *
 *   prod    the production CPU path (forward_token_raw_swa_cpu_decode_scratch)
 *   b1      the batch driver at B=1 with the best (batched) impls
 *   batch   the batch driver with questions grouped into lanes (default 8 per
 *           group), lanes RETIRING as they hit EOS -- the continuous-batching
 *           shape, with per-step active-set compaction
 *
 * The load-bearing assertion is EXACT generated-token-stream equality of b1
 * and batch against prod for every question: bitwise logits parity makes
 * score equality a theorem, so any score difference IS a stream divergence
 * IS a parity bug.  The graded score is reported for eyeballing (thinking is
 * disabled and generation capped, so treat the absolute score as noise --
 * the point is that all three columns are the same number).
 *
 * Build: make ds4_batch_eval.  Runtime is minutes on CPU: 10 short prefills
 * plus <= --max-gen greedy tokens per question per config.
 */

#include "../ds4.c"
#include "ds4_batch_testlib.inc"

#include <inttypes.h>

#define EVAL_MAX_CHOICES 10

typedef struct {
    const char *source;
    const char *id;
    const char *domain;
    const char *title;
    const char *question;
    const char *choice[EVAL_MAX_CHOICES];
    const char *answer;
} eval_case;

static const eval_case be_cases[] = {
    {
        .source = "GPQA Diamond",
        .id = "recNu3MXkvWUzHZr9",
        .domain = "Physics",
        .title = "An intelligent civilization in the Large Magellanic Cloud has",
        .question = "An intelligent civilization in the Large Magellanic Cloud has engineered an extraordinary spacecraft capable of traveling at a substantial fraction of the speed of light. The average lifetime of these aliens is roughly 150 solar years. Now, having Earth as their destination in mind, they are determined to travel with this spacecraft at a constant speed of 0.99999987*c, where c is the speed of light. Approximately, how long will it take for their 22 years old astronaut (from the point of view of the astronaut) to reach the Earth using this incredibly fast spacecraft?",
        .choice[0] = "72 years",
        .choice[1] = "81 years",
        .choice[2] = "The astronaut will die before reaching to the Earth.",
        .choice[3] = "77 years",
        .answer = "B",
    },
    {
        .source = "SuperGPQA",
        .id = "001b51d76b4d422988f2c11f104a2c6c",
        .domain = "Agronomy",
        .title = "In production, grass powder is often pressed into pellets , and",
        .question = "In production, grass powder is often pressed into pellets , and crushed hay is processed into ____, grass cake.",
        .choice[0] = "a sheet of paper",
        .choice[1] = "a box of flowers",
        .choice[2] = "a block of grass",
        .choice[3] = "a pot of mud",
        .choice[4] = "a pile of dirt",
        .choice[5] = "a bush of herbs",
        .choice[6] = "a roll of hay",
        .choice[7] = "a stack of leaves",
        .choice[8] = "a sack of grain",
        .choice[9] = "a bundle of sticks",
        .answer = "C",
    },
    {
        .source = "GPQA Diamond",
        .id = "recoiTJPGUmzAkief",
        .domain = "Physics",
        .title = "Imagine an uncharged spherical conductor of radius $R$ having a",
        .question = "Imagine an uncharged spherical conductor of radius $R$ having a small spherical cavity inside. The centre of the cavity is separated by a distance $s$ from the centre of the spherical conductor. The radius of the cavity is $r$, and $r<R$. Now consider a small amount of positive charge $+q$ is somehow placed somewhere inside the cavity. What is the magnitude of the electric field $\\vec{E}$ at a point P (outside the spherical conductor) of distance $L$ from the centre of the spherical conductor? Note, the distance of the point P from the centre of the cavity is $l$. Here, l, L > R. The angle between $l$ and $s$ is $\\theta$",
        .choice[0] = "$E = \\dfrac{1}{4 \\pi \\epsilon_o} \\dfrac{q}{(l-s \\cos\\theta)^2}$",
        .choice[1] = "$E = \\dfrac{1}{4 \\pi \\epsilon_o} \\dfrac{q}{l^2}$",
        .choice[2] = "$E = \\dfrac{1}{4 \\pi \\epsilon_o} \\dfrac{q}{L^2}$",
        .choice[3] = "$E = \\dfrac{1}{4 \\pi \\epsilon_o} \\dfrac{q}{(l+s \\cos\\theta)^2}$",
        .answer = "C",
    },
    {
        .source = "SuperGPQA",
        .id = "b7e20eac98764fb0bf30e8366d951daa",
        .domain = "Engineering",
        .title = "Given a brick masonry compression member with $e / h=0.18$;",
        .question = "Given a brick masonry compression member with $e / h=0.18$; height-to-thickness ratio $\\beta=17$, seismic fortification intensity of 7 degrees, and Class $\\mathbf{II}$ site soil, please select a masonry structural component plan that is safe and reliable, economically reasonable, and convenient for construction is().",
        .choice[0] = "Rammed earth wall with a smooth finish and vibration resistance core",
        .choice[1] = "Fired-clay bricks laid with vertical hollow cores and cement grout",
        .choice[2] = "Double-wythe brickwork with no additional structural reinforcement",
        .choice[3] = "Interlocked clay tiles with hydraulic cement overlay layer",
        .choice[4] = "Plain brickwork with an external stucco finish for added resistance",
        .choice[5] = "Solid concrete blocks with a thin layer of non-structural mortar",
        .choice[6] = "Lightweight aerated concrete blocks with surface bonding agent",
        .choice[7] = "Masonry wall with external veneer and minimal reinforcement component",
        .choice[8] = "Hollow-core brick masonry with unbonded reinforcing bars",
        .choice[9] = "Composite masonry of brickwork and reinforced concrete surface layer or reinforced mortar layer",
        .answer = "J",
    },
    {
        .source = "GPQA Diamond",
        .id = "rec4UqStf9WUVif1f",
        .domain = "Physics",
        .title = "Find KE of product particles in, Pi(+) = mu(+) + nu here Pi(+)",
        .question = "Find KE of product particles in,\nPi(+) = mu(+) + nu\nhere Pi(+) is stationary.\nRest mass of Pi(+) & mu(+) is 139.6 MeV & 105.7 MeV respectively.",
        .choice[0] = "7.2 MeV, 32.8 MeV",
        .choice[1] = "4.12 MeV, 29.8 MeV",
        .choice[2] = "2.84 MeV, 26.8 MeV",
        .choice[3] = "3.52 MeV, 20.8 MeV",
        .answer = "B",
    },
    {
        .source = "SuperGPQA",
        .id = "4a1d1780a93f4093b6fb7d3c314cbea8",
        .domain = "Engineering",
        .title = "What is the key factor in selecting a reasonable amount of",
        .question = "What is the key factor in selecting a reasonable amount of blasting charge in mining blasting operations?",
        .choice[0] = "ore thickness",
        .choice[1] = "blast pattern",
        .choice[2] = "mine depth",
        .choice[3] = "mine ventilation",
        .choice[4] = "ore hardness",
        .choice[5] = "ore grade",
        .choice[6] = "ore density",
        .choice[7] = "mine area",
        .choice[8] = "ore composition",
        .choice[9] = "blast timing",
        .answer = "E",
    },
    {
        .source = "GPQA Diamond",
        .id = "recgI6tUQ7RLJRWGx",
        .domain = "Physics",
        .title = "For a magnetic field \\vec{B}, parallel to Oz, with small values",
        .question = "For a magnetic field \\vec{B}, parallel to Oz, with small values of m (orbital magnetic quantum number) and B=1T, compare the order of magnitude of the paramagnetic coupling term with transition energy \\Delta E of Hydrogen atom with wavelength \\lambda=0.4861\\mu m.\n\nPS: for the maths use an online LaTeX editor.",
        .choice[0] = "\\left\\langle H\\right\\rangle =\\Delta E",
        .choice[1] = "\\left\\langle H\\right\\rangle \\ll\\Delta E",
        .choice[2] = "\\left\\langle H\\right\\rangle \\gg\\Delta E",
        .choice[3] = "\\left\\langle H\\right\\rangle >\\Delta E",
        .answer = "B",
    },
    {
        .source = "SuperGPQA",
        .id = "6082513c8dba4ec68aa68f1bf5854d09",
        .domain = "Law",
        .title = "What is the concept called that suggests crime can be reduced",
        .question = "What is the concept called that suggests crime can be reduced by altering the physical features of an environment?",
        .choice[0] = "Defensible space",
        .choice[1] = "Zone of transition",
        .choice[2] = "Sanitized zone",
        .choice[3] = "Defended area",
        .choice[4] = "Environmental design",
        .choice[5] = "Environmental modification",
        .choice[6] = "Defended space",
        .choice[7] = "None of the other choices",
        .choice[8] = "Environmental deterrence",
        .choice[9] = "Environmental defense",
        .answer = "A",
    },
    {
        .source = "GPQA Diamond",
        .id = "recNFJjE5PPTqVJGv",
        .domain = "Chemistry",
        .title = "Determine the pH of the solution of 500 mL of 0.1 M CH3COOH, 400",
        .question = "Determine the pH of the solution of 500 mL of 0.1 M CH3COOH, 400 mL of 0.2 M HCl, and 300 mL of 0.3 M Ba(OH)2.",
        .choice[0] = "8.92",
        .choice[1] = "8.68",
        .choice[2] = "1.38",
        .choice[3] = "12.62",
        .answer = "D",
    },
    {
        .source = "SuperGPQA",
        .id = "7ca71b86327744b78e93185a45bc5cef",
        .domain = "Medicine",
        .title = "Fresh Rehmannia has a light orange exterior and a fleshy",
        .question = "Fresh Rehmannia has a light orange exterior and a fleshy texture. It is easy to break, ________.",
        .choice[0] = "Often has a grainy consistency.",
        .choice[1] = "Flavor is extremely sharp and pungent.",
        .choice[2] = "Characteristic fragrance is absent.",
        .choice[3] = "Cross-section is dark brown or black.",
        .choice[4] = "Color is green and very fibrous.",
        .choice[5] = "Presents a salty and tangy flavor.",
        .choice[6] = "Frequently has a tart aftertaste.",
        .choice[7] = "Taste is very sour and spicy.",
        .choice[8] = "Slightly sweet, slightly bitter.",
        .choice[9] = "Texture is crunchy and dry.",
        .answer = "I",
    },
};

#define BE_N_CASES (sizeof(be_cases) / sizeof(be_cases[0]))
#define BE_MAX_GEN 256
#define BE_MAX_GROUP 8

typedef struct {
    const char *model_path;
    int threads;
    int max_gen;
    int group;
    int ctx;
} be_args;

static ds4_engine *be_engine;
static be_args be_arg;

typedef struct {
    ds4_tokens tokens;
    uint32_t pos0;
    ds4_kv_cache cache;    /* pristine post-prefill; cloned per config */
    float *logits0;
} be_snapshot;

static be_snapshot be_snap[BE_N_CASES];

typedef struct {
    int toks[BE_MAX_GEN];
    int n;
    bool hit_eos;
} be_stream;

static void be_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ds4_batch_eval: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(2);
}

/* ---------------------------------------------------------- prompt */

static char *be_render_prompt(const eval_case *tc) {
    size_t cap = strlen(tc->question) + 4096;
    for (int i = 0; i < EVAL_MAX_CHOICES && tc->choice[i]; i++) cap += strlen(tc->choice[i]) + 8;
    char *buf = xmalloc(cap);
    char *p = buf;
    p += snprintf(p, cap - (size_t)(p - buf),
                  "<\xef\xbd\x9c" "User" "\xef\xbd\x9c" ">"
                  "Answer this multiple-choice question. Reply briefly and end "
                  "with a line of the form ANSWER: <letter>.\n\n%s\n\n",
                  tc->question);
    for (int i = 0; i < EVAL_MAX_CHOICES && tc->choice[i]; i++) {
        p += snprintf(p, cap - (size_t)(p - buf), "%c) %s\n", 'A' + i, tc->choice[i]);
    }
    /* Assistant marker + a literal </think> so generation starts in nothink
     * mode, exactly as ds4_chat_append_assistant_prefix() renders it. */
    snprintf(p, cap - (size_t)(p - buf),
             "<\xef\xbd\x9c" "Assistant" "\xef\xbd\x9c" ">" "</think>");
    return buf;
}

static void be_prefill(uint32_t qi) {
    be_snapshot *snap = &be_snap[qi];
    char *text = be_render_prompt(&be_cases[qi]);
    memset(&snap->tokens, 0, sizeof(snap->tokens));
    ds4_tokenize_rendered_chat(be_engine, text, &snap->tokens);
    free(text);
    if (snap->tokens.len < 8) be_die("question %u rendered too short", qi);
    if ((uint32_t)snap->tokens.len + (uint32_t)be_arg.max_gen + 2 > (uint32_t)be_arg.ctx) {
        be_die("question %u prompt (%d tok) + max-gen exceeds --ctx %d",
               qi, snap->tokens.len, be_arg.ctx);
    }

    kv_cache_init(&snap->cache, (uint32_t)be_arg.ctx, 0);
    snap->logits0 = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    const double t0 = now_sec();
    prefill_layer_major_cpu(snap->logits0, &be_engine->model, &be_engine->weights,
                            &snap->cache, &snap->tokens, NULL, 0.0f, 0.0f);
    snap->pos0 = (uint32_t)snap->tokens.len;
    fprintf(stderr, "  prefill q%02u %-18s %4d tok  %5.1fs\n",
            qi, be_cases[qi].source, snap->tokens.len, now_sec() - t0);
}

/* ---------------------------------------------------------- decoding */

/* Production path: greedy from the prefill logits until EOS or cap. */
static void be_decode_prod(uint32_t qi, be_stream *out) {
    be_snapshot *snap = &be_snap[qi];
    ds4_kv_cache cache;
    bt_kv_cache_clone(&cache, &snap->cache, (uint32_t)be_arg.ctx);
    ds4_cpu_decode_scratch scratch;
    cpu_decode_scratch_init(&scratch, (uint32_t)be_arg.ctx);
    float *logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));

    memset(out, 0, sizeof(*out));
    int token = sample_argmax(snap->logits0, DS4_N_VOCAB);
    uint32_t pos = snap->pos0;
    out->toks[out->n++] = token;
    while (token != be_engine->vocab.eos_id && out->n < be_arg.max_gen) {
        forward_token_raw_swa_cpu_decode_scratch(logits, &be_engine->model,
                                                 &be_engine->weights, &cache,
                                                 token, pos, NULL, 0.0f, 0.0f,
                                                 &scratch);
        token = sample_argmax(logits, DS4_N_VOCAB);
        out->toks[out->n++] = token;
        pos++;
    }
    out->hit_eos = token == be_engine->vocab.eos_id;

    free(logits);
    cpu_decode_scratch_free(&scratch);
    kv_cache_free(&cache);
}

typedef struct {
    ds4_batch_lane lane;
    ds4_kv_cache cache;
    ds4_cpu_decode_scratch scratch;
    float *cur, *next, *logits;
    be_stream *out;
    bool done;
} be_live_lane;

static void be_live_lane_init(be_live_lane *ll, uint32_t qi, be_stream *out) {
    be_snapshot *snap = &be_snap[qi];
    const uint64_t hc_dim = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    memset(ll, 0, sizeof(*ll));
    bt_kv_cache_clone(&ll->cache, &snap->cache, (uint32_t)be_arg.ctx);
    cpu_decode_scratch_init(&ll->scratch, (uint32_t)be_arg.ctx);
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
    ll->out = out;
    memset(out, 0, sizeof(*out));
    out->toks[out->n++] = ll->lane.token;
    if (ll->lane.token == be_engine->vocab.eos_id) {
        out->hit_eos = true;
        ll->done = true;
    }
}

static void be_live_lane_free(be_live_lane *ll) {
    kv_cache_free(&ll->cache);
    cpu_decode_scratch_free(&ll->scratch);
    free(ll->cur);
    free(ll->next);
    free(ll->logits);
}

/* Batch driver over questions qs[0..n-1], lanes retiring on EOS/cap with
 * per-step active-set compaction (n == 1 is the b1 config). */
static void be_decode_batch(const uint32_t *qs, uint32_t n, be_stream *streams) {
    if (n > BE_MAX_GROUP) be_die("group too large");
    be_live_lane live[BE_MAX_GROUP];
    for (uint32_t i = 0; i < n; i++) be_live_lane_init(&live[i], qs[i], &streams[qs[i]]);

    ds4_batch_driver drv;
    memset(&drv, 0, sizeof(drv));
    drv.impls = ds4_batch_impls_best();

    for (;;) {
        ds4_batch_lane lanes[BE_MAX_GROUP];
        uint32_t idx[BE_MAX_GROUP];
        uint32_t n_active = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (live[i].done) continue;
            lanes[n_active] = live[i].lane;
            idx[n_active] = i;
            n_active++;
        }
        if (n_active == 0) break;
        ds4_batch_decode_step(&drv, &be_engine->model, &be_engine->weights, lanes, n_active);
        for (uint32_t a = 0; a < n_active; a++) {
            be_live_lane *ll = &live[idx[a]];
            ll->lane = lanes[a]; /* keep the driver's cur/next swap */
            const int token = sample_argmax(ll->lane.logits, DS4_N_VOCAB);
            ll->out->toks[ll->out->n++] = token;
            ll->lane.token = token;
            ll->lane.pos++;
            if (token == be_engine->vocab.eos_id) {
                ll->out->hit_eos = true;
                ll->done = true;
            } else if (ll->out->n >= be_arg.max_gen) {
                ll->done = true;
            }
        }
    }

    ds4_batch_driver_free_scratch(&drv);
    for (uint32_t i = 0; i < n; i++) be_live_lane_free(&live[i]);
}

/* ---------------------------------------------------------- grading */

static char *be_detok(const be_stream *s) {
    const ds4_vocab *vocab = &be_engine->vocab;
    size_t cap = 16;
    for (int i = 0; i < s->n; i++) {
        const int id = s->toks[i];
        if (id >= 0 && id < vocab->n_vocab) cap += vocab->token[id].len;
    }
    char *buf = xmalloc(cap);
    char *p = buf;
    for (int i = 0; i < s->n; i++) {
        const int id = s->toks[i];
        if (id < 0 || id >= vocab->n_vocab || id == vocab->eos_id) continue;
        memcpy(p, vocab->token[id].ptr, vocab->token[id].len);
        p += vocab->token[id].len;
    }
    *p = 0;
    return buf;
}

static const char *be_strcasestr(const char *hay, const char *needle) {
    const size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        if (strncasecmp(p, needle, nlen) == 0) return p;
    }
    return NULL;
}

/* Last "ANSWER" mention wins; the letter is the first standalone A..J on the
 * rest of that line, so "ANSWER: C", "answer is (C)" and "The answer: **C**"
 * all grade C.  Deliberately simpler than ds4-eval's full extractor, which
 * exists for free-form thinking output this smoke test does not produce. */
static char be_extract_letter(const char *text, uint32_t n_choices) {
    const char *last = NULL;
    for (const char *p = text; (p = be_strcasestr(p, "ANSWER")) != NULL; p++) last = p;
    if (!last) return 0;
    for (const char *p = last + 6; *p && *p != '\n'; p++) {
        const char c = *p;
        if (c < 'A' || c >= (char)('A' + n_choices)) continue;
        const bool bound_left = !isalnum((unsigned char)p[-1]);
        const bool bound_right = !isalpha((unsigned char)p[1]);
        if (bound_left && bound_right) return c;
    }
    return 0;
}

static bool be_streams_equal(const be_stream *a, const be_stream *b) {
    if (a->n != b->n) return false;
    return memcmp(a->toks, b->toks, (size_t)a->n * sizeof(int)) == 0;
}

/* -------------------------------------------------------------- main */

static void be_usage(void) {
    fprintf(stderr,
        "usage: ds4_batch_eval [--model PATH] [--threads N] [--max-gen N] [--group N] [--ctx N]\n"
        "  three-way decode-config benchmark smoke test (see file header)\n");
}

int main(int argc, char **argv) {
    memset(&be_arg, 0, sizeof(be_arg));
    be_arg.model_path = getenv("DS4_TEST_MODEL");
    if (!be_arg.model_path || !be_arg.model_path[0]) be_arg.model_path = "ds4flash.gguf";
    be_arg.max_gen = BE_MAX_GEN;
    be_arg.group = BE_MAX_GROUP;
    be_arg.ctx = 1536;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const bool more = i + 1 < argc;
        if (!strcmp(a, "--model") && more) be_arg.model_path = argv[++i];
        else if (!strcmp(a, "--threads") && more) be_arg.threads = atoi(argv[++i]);
        else if (!strcmp(a, "--max-gen") && more) be_arg.max_gen = atoi(argv[++i]);
        else if (!strcmp(a, "--group") && more) be_arg.group = atoi(argv[++i]);
        else if (!strcmp(a, "--ctx") && more) be_arg.ctx = atoi(argv[++i]);
        else { be_usage(); return 2; }
    }
    if (be_arg.max_gen < 8 || be_arg.max_gen > BE_MAX_GEN ||
        be_arg.group < 1 || be_arg.group > BE_MAX_GROUP) {
        be_usage();
        return 2;
    }

    setenv("DS4_LOCK_FILE", "/tmp/ds4_batch_eval.lock", 0);

    ds4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = be_arg.model_path;
    opt.backend = DS4_BACKEND_CPU;
    opt.power_percent = 100;
    opt.n_threads = be_arg.threads;
    fprintf(stderr, "opening %s (CPU backend)...\n", be_arg.model_path);
    if (ds4_engine_open(&be_engine, &opt) != 0 || !be_engine) {
        be_die("engine open failed for %s", be_arg.model_path);
    }

    fprintf(stderr, "prefilling %u questions...\n", (unsigned)BE_N_CASES);
    for (uint32_t qi = 0; qi < BE_N_CASES; qi++) be_prefill(qi);

    static be_stream prod[BE_N_CASES], b1[BE_N_CASES], batch[BE_N_CASES];

    fprintf(stderr, "decoding: prod...\n");
    const double t_prod0 = now_sec();
    for (uint32_t qi = 0; qi < BE_N_CASES; qi++) be_decode_prod(qi, &prod[qi]);
    const double t_prod = now_sec() - t_prod0;

    fprintf(stderr, "decoding: b1...\n");
    const double t_b10 = now_sec();
    for (uint32_t qi = 0; qi < BE_N_CASES; qi++) {
        uint32_t qs[1] = { qi };
        be_decode_batch(qs, 1, b1);
    }
    const double t_b1 = now_sec() - t_b10;

    fprintf(stderr, "decoding: batch (groups of <=%d)...\n", be_arg.group);
    const double t_batch0 = now_sec();
    for (uint32_t base = 0; base < BE_N_CASES; base += (uint32_t)be_arg.group) {
        uint32_t qs[BE_MAX_GROUP];
        uint32_t n = 0;
        for (uint32_t qi = base; qi < BE_N_CASES && n < (uint32_t)be_arg.group; qi++) {
            qs[n++] = qi;
        }
        be_decode_batch(qs, n, batch);
    }
    const double t_batch = now_sec() - t_batch0;

    int score_prod = 0, score_b1 = 0, score_batch = 0;
    int divergences = 0;
    uint64_t total_toks = 0;
    fprintf(stderr, "\n%-4s %-22s %3s | %4s %4s %5s | %3s %5s %6s\n",
            "q", "source", "key", "prod", "b1", "batch", "gen", "eos", "equal");
    for (uint32_t qi = 0; qi < BE_N_CASES; qi++) {
        const eval_case *tc = &be_cases[qi];
        uint32_t n_choices = 0;
        while (n_choices < EVAL_MAX_CHOICES && tc->choice[n_choices]) n_choices++;

        char letters[3] = { 0, 0, 0 };
        const be_stream *streams[3] = { &prod[qi], &b1[qi], &batch[qi] };
        for (int c = 0; c < 3; c++) {
            char *text = be_detok(streams[c]);
            letters[c] = be_extract_letter(text, n_choices);
            free(text);
        }
        score_prod  += letters[0] == tc->answer[0];
        score_b1    += letters[1] == tc->answer[0];
        score_batch += letters[2] == tc->answer[0];
        total_toks += (uint64_t)prod[qi].n;

        const bool eq_b1 = be_streams_equal(&prod[qi], &b1[qi]);
        const bool eq_batch = be_streams_equal(&prod[qi], &batch[qi]);
        if (!eq_b1 || !eq_batch) divergences++;
        fprintf(stderr, "%-4u %-22s %3s | %4c %4c %5c | %3d %5s %6s\n",
                qi, tc->source, tc->answer,
                letters[0] ? letters[0] : '-',
                letters[1] ? letters[1] : '-',
                letters[2] ? letters[2] : '-',
                prod[qi].n, prod[qi].hit_eos ? "yes" : "cap",
                (eq_b1 && eq_batch) ? "yes" : "NO");
    }

    fprintf(stderr, "\nscore: prod %d/%u  b1 %d/%u  batch %d/%u   (must all match)\n",
            score_prod, (unsigned)BE_N_CASES, score_b1, (unsigned)BE_N_CASES,
            score_batch, (unsigned)BE_N_CASES);
    fprintf(stderr, "decode wall: prod %.1fs  b1 %.1fs  batch %.1fs  (%" PRIu64 " toks/config)\n",
            t_prod, t_b1, t_batch, total_toks);
    if (divergences == 0 && score_prod == score_b1 && score_prod == score_batch) {
        fprintf(stderr, "\nPASS: all three configs produced identical token streams\n");
        return 0;
    }
    fprintf(stderr, "\nFAIL: %d question(s) diverged across configs\n", divergences);
    return 1;
}
