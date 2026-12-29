/* Single-thread C kernels for the deployed policies, one observation at a time.
 * Used by scripts/compiled_latency.py, which builds the arrays, checks every
 * kernel against the original model.predict and then times it.
 *
 * Each model type has two variants, both timed, the faster one reported, so no
 * agent is judged on a kernel that happens to suit another one better:
 *   MLP            0: weights by input column (axpy)   1: by output row (dot)
 *   binary trees   0: walk until a leaf, one tree at a time
 *                  1: fixed number of levels, no branches, 8 trees interleaved
 *   oblivious      0: each tree to its own depth
 *                  1: padded to the ensemble's depth, no data-dependent branch
 * TERL and GBRL's greedy ensembles go through the same binary-tree kernels.
 *
 * Discrete actions (n_scores > 0): the policy computes one score per action and
 * the action is the first index of the largest score, as numpy's argmax.  TERL's
 * discrete actor has one tree per action per round, each leaf holding a single
 * value for that tree's action (tout[tree]); those trees use the scalar-leaf
 * kernels below instead of padding every leaf to n_scores values.
 * +inf thresholds are stored as FLT_MAX because of -ffast-math.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define MAXW 1024
typedef struct { float thr; int32_t left, feat, leaf; } node_t;   /* right = left+1 */

typedef struct {
    int32_t kind, variant, n_in, n_out;
    /* MLP */
    int32_t n_layers, act;              /* act: 0 relu, 1 tanh (hidden layers) */
    const int32_t *width;               /* n_layers + 1 entries */
    const float *w, *b;                 /* layers back to back; layout by variant */
    /* trees */
    int32_t n_trees, depth;
    const int32_t *root;                /* binary: root node; oblivious: first leaf */
    const int32_t *tdepth;              /* oblivious, variant 0 */
    const node_t *nodes;
    const float *cthr;                  /* oblivious: n_trees x depth */
    const int32_t *cfeat;
    const float *values;                /* leaves x n_out, learning rate included */
    const float *bias, *lo, *hi;
    /* discrete actions */
    int32_t n_scores;                   /* 0: continuous output */
    const int32_t *tout;                /* per tree: its action (scalar leaves) */
} policy_t;

/* exp-based tanh without branches, so that the compiler can vectorise it */
static inline float tanh_v(float x) {
    float y = 2.0f * x;
    y = y > 40.0f ? 40.0f : (y < -40.0f ? -40.0f : y);
    float k = floorf(y * 1.44269504088896341f + 0.5f);
    float r = y - k * 0.693359375f + k * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f; p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f; p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f; p = p * r * r + r + 1.0f;
    union { int32_t i; float f; } u;
    u.i = ((int32_t)k + 127) << 23;
    float e = p * u.f;
    return (e - 1.0f) / (e + 1.0f);
}

static inline void mlp(const policy_t *p, const float *x, float *out) {
    float buf[2][MAXW] __attribute__((aligned(64)));
    const float *w = p->w, *b = p->b, *in = x;
    for (int l = 0; l < p->n_layers; l++) {
        const int ni = p->width[l], no = p->width[l + 1];
        float *restrict o = buf[l & 1];
        if (p->variant == 0) {
            memcpy(o, b, sizeof(float) * no);
            int i = 0;
            for (; i + 4 <= ni; i += 4) {
                const float a0 = in[i], a1 = in[i+1], a2 = in[i+2], a3 = in[i+3];
                const float *restrict c = w + (size_t)i * no;
                for (int j = 0; j < no; j++)
                    o[j] += a0*c[j] + a1*c[j+no] + a2*c[j+2*no] + a3*c[j+3*no];
            }
            for (; i < ni; i++) {
                const float a = in[i]; const float *restrict c = w + (size_t)i * no;
                for (int j = 0; j < no; j++) o[j] += a * c[j];
            }
        } else {
            int j = 0;
            for (; j + 4 <= no; j += 4) {
                const float *restrict r = w + (size_t)j * ni;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int i = 0; i < ni; i++) {
                    s0 += r[i]*in[i];        s1 += r[i+ni]*in[i];
                    s2 += r[i+2*ni]*in[i];   s3 += r[i+3*ni]*in[i];
                }
                o[j] = s0 + b[j]; o[j+1] = s1 + b[j+1];
                o[j+2] = s2 + b[j+2]; o[j+3] = s3 + b[j+3];
            }
            for (; j < no; j++) {
                const float *restrict r = w + (size_t)j * ni;
                float s = b[j];
                for (int i = 0; i < ni; i++) s += r[i] * in[i];
                o[j] = s;
            }
        }
        if (l + 1 < p->n_layers) {
            if (p->act) for (int j = 0; j < no; j++) o[j] = tanh_v(o[j]);
            else        for (int j = 0; j < no; j++) o[j] = o[j] > 0 ? o[j] : 0;
        }
        w += (size_t)ni * no; b += no; in = o;
    }
    memcpy(out, in, sizeof(float) * p->width[p->n_layers]);
}

#define ADD(leafno) do { const float *v_ = p->values + (size_t)(leafno) * D; \
                         for (int d = 0; d < D; d++) acc[d] += v_[d]; } while (0)

static inline __attribute__((always_inline))
void binary_walk(const policy_t *p, const float *x, float *acc, const int D) {
    const node_t *n = p->nodes;
    for (int t = 0; t < p->n_trees; t++) {
        int32_t j = p->root[t];
        while (n[j].leaf < 0) j = n[j].left + (x[n[j].feat] >= n[j].thr);
        ADD(n[j].leaf);
    }
}

static inline __attribute__((always_inline))
void binary_fixed(const policy_t *p, const float *x, float *acc, const int D, const int L) {
    const node_t *n = p->nodes;
    int t = 0;
    for (; t + 8 <= p->n_trees; t += 8) {
        int32_t j[8];
        for (int k = 0; k < 8; k++) j[k] = p->root[t + k];
        for (int l = 0; l < L; l++)
            for (int k = 0; k < 8; k++) {
                const node_t *q = n + j[k];
                j[k] = q->left + (x[q->feat] >= q->thr);
            }
        for (int k = 0; k < 8; k++) ADD(n[j[k]].leaf);
    }
    for (; t < p->n_trees; t++) {
        int32_t j = p->root[t];
        for (int l = 0; l < L; l++) j = n[j].left + (x[n[j].feat] >= n[j].thr);
        ADD(n[j].leaf);
    }
}

/* scalar leaves: tree t adds one value to output tout[t] */
static inline __attribute__((always_inline))
void binary_walk_s(const policy_t *p, const float *x, float *acc) {
    const node_t *n = p->nodes;
    for (int t = 0; t < p->n_trees; t++) {
        int32_t j = p->root[t];
        while (n[j].leaf < 0) j = n[j].left + (x[n[j].feat] >= n[j].thr);
        acc[p->tout[t]] += p->values[n[j].leaf];
    }
}

static inline __attribute__((always_inline))
void binary_fixed_s(const policy_t *p, const float *x, float *acc, const int D, const int L) {
    const node_t *n = p->nodes;
    (void)D;
    int t = 0;
    for (; t + 8 <= p->n_trees; t += 8) {
        int32_t j[8];
        for (int k = 0; k < 8; k++) j[k] = p->root[t + k];
        for (int l = 0; l < L; l++)
            for (int k = 0; k < 8; k++) {
                const node_t *q = n + j[k];
                j[k] = q->left + (x[q->feat] >= q->thr);
            }
        for (int k = 0; k < 8; k++) acc[p->tout[t + k]] += p->values[n[j[k]].leaf];
    }
    for (; t < p->n_trees; t++) {
        int32_t j = p->root[t];
        for (int l = 0; l < L; l++) j = n[j].left + (x[n[j].feat] >= n[j].thr);
        acc[p->tout[t]] += p->values[n[j].leaf];
    }
}

static inline __attribute__((always_inline))
void obl_var(const policy_t *p, const float *x, float *acc, const int D) {
    const int S = p->depth;
    for (int t = 0; t < p->n_trees; t++) {
        const float *c = p->cthr + (size_t)t * S; const int32_t *f = p->cfeat + (size_t)t * S;
        int leaf = 0;
        for (int l = 0; l < p->tdepth[t]; l++) leaf |= (x[f[l]] >= c[l]) << l;
        ADD(p->root[t] + leaf);
    }
}

static inline __attribute__((always_inline))
void obl_fixed(const policy_t *p, const float *x, float *acc, const int D, const int L) {
    for (int t = 0; t < p->n_trees; t++) {
        const float *c = p->cthr + (size_t)t * L; const int32_t *f = p->cfeat + (size_t)t * L;
        int leaf = 0;
        for (int l = 0; l < L; l++) leaf |= (x[f[l]] >= c[l]) << l;
        ADD(p->root[t] + leaf);
    }
}

/* Constant depth and action count let the compiler unroll: same for all trees. */
#define DEPTHS(F, D) switch (p->depth) { \
    case 1: F(p,x,acc,D,1); break; case 2: F(p,x,acc,D,2); break; \
    case 3: F(p,x,acc,D,3); break; case 4: F(p,x,acc,D,4); break; \
    case 5: F(p,x,acc,D,5); break; case 6: F(p,x,acc,D,6); break; \
    default: F(p,x,acc,D,p->depth); }
#define TREES(D) do { \
    if (p->tout) { if (p->variant == 0) binary_walk_s(p,x,acc); else DEPTHS(binary_fixed_s,D) } \
    else if (p->kind == 1) { if (p->variant == 0) binary_walk(p,x,acc,D); else DEPTHS(binary_fixed,D) } \
    else              { if (p->variant == 0) obl_var(p,x,acc,D);     else DEPTHS(obl_fixed,D) } } while (0)

/* the policy's raw outputs: actions (continuous) or action scores (discrete) */
static inline void scores(const policy_t *p, const float *x, float *out) {
    const int D = p->n_scores ? p->n_scores : p->n_out;
    if (p->kind == 0) mlp(p, x, out);
    else {
        float acc[64];
        for (int d = 0; d < D; d++) acc[d] = p->bias[d];
        if (D == 2) TREES(2);
        else if (D == 6) TREES(6);
        else if (D == 37) TREES(37);
        else TREES(D);
        memcpy(out, acc, sizeof(float) * D);
    }
}

__attribute__((noinline)) void act(const policy_t *p, const float *x, float *out) {
    if (p->n_scores) {
        float s[64];
        scores(p, x, s);
        int best = 0;
        for (int d = 1; d < p->n_scores; d++) if (s[d] > s[best]) best = d;
        out[0] = (float)best;
        return;
    }
    scores(p, x, out);
    for (int d = 0; d < p->n_out; d++)
        out[d] = out[d] < p->lo[d] ? p->lo[d] : (out[d] > p->hi[d] ? p->hi[d] : out[d]);
}

void act_all(const policy_t *p, const float *X, int n, float *out) {
    for (int i = 0; i < n; i++) act(p, X + (size_t)i * p->n_in, out + (size_t)i * p->n_out);
}

/* raw scores, for checking near ties of discrete policies */
void scores_all(const policy_t *p, const float *X, int n, float *out) {
    const int D = p->n_scores ? p->n_scores : p->n_out;
    for (int i = 0; i < n; i++) scores(p, X + (size_t)i * p->n_in, out + (size_t)i * D);
}

/* ns per action in one pass over the observations, repeated `inner` times */
double time_pass(const policy_t *p, const float *X, int n, int inner, float *sink) {
    struct timespec a, b; float o[64]; float s = 0;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < inner; r++)
        for (int i = 0; i < n; i++) { act(p, X + (size_t)i * p->n_in, o); s += o[0]; }
    clock_gettime(CLOCK_MONOTONIC, &b);
    *sink += s;
    return ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / ((double)n * inner);
}
