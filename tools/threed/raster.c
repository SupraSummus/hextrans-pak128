/* The loops of the renderer over triangles and samples (raster.py).

   A bake must give the same bytes on any machine: plain arithmetic in
   double, rounded to float where a buffer holds floats, compiled without
   fused operations (`-ffp-contract=off`) for no CPU in particular.

   A triangle is nine doubles, `x y z` of each corner on the raster.  A
   sample lies in the middle of its cell, at `+ 0.5`, but for a hair. */
#include <math.h>
#include <stdint.h>

/* Edges run through the middles of many cells, where the last bit of a
   corner, which differs between machines, would choose the side: so a sample
   lies this far beside it.  Not equally far both ways, for the tile grid has
   edges of 45 degrees too, and up more than right, so that what ends at the
   edges of the hex has the pixels of the engine's tile. */
#define HAIR_X 0.7e-5
#define HAIR_Y -1e-5

/* Of two faces in one plane rounding would choose now this one, now that:
   so a face must be nearer than one drawn before it by this much, and one
   seen from behind, as where a box stands against a wall, by more. */
#define NEARER 1e-5

typedef struct {
    int x0, x1, y0, y1;                 /* the box to look in, inclusive */
    double ax, bx, ay, by, x2, y2, d;
} Edges;

static int edges(const double *v, int h, int w, Edges *e)
{
    double lx = fmin(v[0], fmin(v[3], v[6])), hx = fmax(v[0], fmax(v[3], v[6]));
    double ly = fmin(v[1], fmin(v[4], v[7])), hy = fmax(v[1], fmax(v[4], v[7]));
    if (!(hx >= 0 && hy >= 0 && lx <= w && ly <= h))
        return 0;
    e->x0 = (int)fmax(floor(lx), 0);
    e->y0 = (int)fmax(floor(ly), 0);
    e->x1 = (int)fmin(ceil(hx), w - 1);
    e->y1 = (int)fmin(ceil(hy), h - 1);
    e->ax = v[4] - v[7];
    e->bx = v[6] - v[3];
    e->ay = v[7] - v[1];
    e->by = v[0] - v[6];
    e->x2 = v[6] - HAIR_X;
    e->y2 = v[7] - HAIR_Y;
    e->d = e->ax * e->by + e->bx * (v[1] - v[7]);
    return fabs(e->d) >= 1e-9;
}

/* The weights of the corners at a sample; whether it is inside. */
static inline int inside(const Edges *e, int x, int y, double *k)
{
    double px = x + 0.5 - e->x2, py = y + 0.5 - e->y2;
    k[0] = (e->ax * px + e->bx * py) / e->d;
    k[1] = (e->ay * px + e->by * py) / e->d;
    k[2] = 1.0 - k[0] - k[1];
    return k[0] >= 0 && k[1] >= 0 && k[2] >= 0;
}

/* The samples `a` to `b` of a row of the box that may be inside: where the
   edges cross the row, a sample wider for `inside` to decide. */
static inline void span(const Edges *e, int y, int *a, int *b)
{
    double py = y + 0.5 - e->y2, lo = e->x0, hi = e->x1;
    double s = e->d > 0 ? 1 : -1;
    double run[3] = {e->ax * s, e->ay * s, -(e->ax + e->ay) * s};
    double at[3] = {e->bx * py * s, e->by * py * s,
                    (e->d - (e->bx + e->by) * py) * s};
    for (int i = 0; i < 3; i++) {
        double x = e->x2 - 0.5 - at[i] / run[i];
        if (run[i] > 1e-6)
            lo = fmax(lo, x - 1);
        else if (run[i] < -1e-6)
            hi = fmin(hi, x + 1);
    }
    *a = (int)ceil(fmin(lo, e->x1 + 1.0));
    *b = (int)floor(fmax(hi, e->x0 - 1.0));
}

static inline double mix(const double *k, double a, double b, double c)
{
    return k[0] * a + k[1] * b + k[2] * c;
}

/* The highest `z` of `n` triangles over each sample of `top`. */
void highest(const double *v, int n, float *top, int h, int w)
{
    for (; n--; v += 9) {
        Edges e;
        double k[3];
        if (!edges(v, h, w, &e))
            continue;
        for (int y = e.y0; y <= e.y1; y++) {
            float *row = top + (int64_t)y * w;
            int a, b;
            span(&e, y, &a, &b);
            for (int x = a; x <= b; x++)
                if (inside(&e, x, y, k)) {
                    float z = (float)mix(k, v[2], v[5], v[8]);
                    if (z > row[x])
                        row[x] = z;
                }
        }
    }
}

/* What each sample shows of `n` triangles: into `win` the number of the
   nearest, -1 for none, and into `depth` how near.  Only samples with
   `todo` set are drawn anew.

   A triangle shows only within the `cut`, the middle of a hex in the plan
   and its bounds `render.HEX_PLAN`; `plan` are its corners there, `x y z`
   too.  Nor does a sample show the triangles of its list of `refused`
   ones, which begins at `first`: an entry is the triangle and the next
   entry, -1 ends it. */
void nearest(const double *v, const double *plan, int n, const double *cut,
             int h, int w, const uint8_t *todo, const int32_t *first,
             const int32_t *refused, float *depth, int32_t *win)
{
    for (int64_t i = 0; i < (int64_t)h * w; i++)
        if (todo[i]) {
            depth[i] = -INFINITY;
            win[i] = -1;
        }
    const double root3 = sqrt(3.0);
    for (int t = 0; t < n; t++, v += 9, plan += 9) {
        Edges e;
        double k[3];
        if (!edges(v, h, w, &e))
            continue;
        const double behind = e.d > 0 ? 2 * NEARER : 0;
        for (int y = e.y0; y <= e.y1; y++) {
            int a, b;
            span(&e, y, &a, &b);
            for (int x = a; x <= b; x++) {
                int64_t i = (int64_t)y * w + x;
                if (!todo[i] || !inside(&e, x, y, k))
                    continue;
                double z = mix(k, v[2], v[5], v[8]) - behind;
                if (!(z > depth[i] + NEARER))
                    continue;
                double px = fabs(mix(k, plan[0], plan[3], plan[6]) - cut[0]);
                double py = fabs(mix(k, plan[1], plan[4], plan[7]) - cut[1]);
                if (!(py <= cut[2] && root3 * px + py <= cut[3]))
                    continue;
                int32_t r = first[i];
                while (r >= 0 && refused[2 * r] != t)
                    r = refused[2 * r + 1];
                if (r >= 0)
                    continue;
                depth[i] = (float)z;
                win[i] = t;
            }
        }
    }
}

/* At `n` samples `at`, `values` given in threes at the corners of the
   triangles, blended between those of the one each shows. */
void blend(const double *v, const int32_t *win, int w, const int64_t *at,
           int n, const double *values, double *out)
{
    int32_t last = -1;
    Edges e;
    double k[3];
    for (; n--; at++, out += 3) {
        int32_t t = win[*at];
        if (t != last)
            edges(v + 9 * (int64_t)t, INT32_MAX, INT32_MAX, &e);
        last = t;
        inside(&e, (int)(*at % w), (int)(*at / w), k);
        const double *c = values + 9 * (int64_t)t;
        for (int i = 0; i < 3; i++)
            out[i] = mix(k, c[i], c[3 + i], c[6 + i]);
    }
}

/* How much light reaches `count` points `p` of normals `n`: see
   `render._ShadowMap.lit`.  `axes` are the map's two and the one towards
   the light. */
void lit(const float *near, int h, int w, const double *axes,
         const double *origin, double cell, const float *p, const float *n,
         const float *aside, double reach, int count, float *out)
{
    for (; count--; p += 3, n += 3, aside += 2) {
        double q[3], at[3];
        for (int i = 0; i < 3; i++)
            q[i] = (float)(p[i] + (float)(n[i] * 0.015f));
        for (int i = 0; i < 3; i++)
            at[i] = q[0] * axes[3 * i] + q[1] * axes[3 * i + 1]
                + q[2] * axes[3 * i + 2];
        double u = floor((at[0] + aside[0] - origin[0]) / cell);
        double v = floor((at[1] + aside[1] - origin[1]) / cell);
        double gap = -INFINITY;
        if (u >= 0 && u < w && v >= 0 && v < h)
            gap = near[(int64_t)v * w + (int64_t)u] - at[2];
        *out++ = gap > 0.01 ? (float)(fmin(gap, reach) / reach) : 1.0f;
    }
}
