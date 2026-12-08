/*
 * heart3d - 3D particle heart, rendered live into an ACLlib window.
 *
 * Ported from the original offline PNG generator (1.c) with three changes:
 *   1. Orientation fixed: the heart's tip now points DOWN (was upside down).
 *      The old projection did  viewy = H - (center + y*ratio)  which flipped
 *      the vertical axis a second time.  Now it is  viewy = center + y*ratio.
 *   2. No image files are written. Every frame is drawn straight to the window
 *      with ACLlib (SetPixel-free: horizontal runs are collapsed into lines).
 *   3. Loops forever through the 30-frame growth cycle instead of exiting.
 *
 * Build: ACLlib project, link libwinmm / libmsimg32 / libkernel32 / libuser32 /
 *        libgdi32 / libole32 / liboleaut32 / libuuid, -mwindows.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "acllib.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CW 600
#define CH 600

static const double world_width  = 0.05;
static const double world_heigth = 0.05;

#define FIXED_POINT_SIZE 20000
static const double fixed_scale_range[2] = { 4.0, 4.3 };
static const double min_scale[3] = { 0.9, 0.9, 0.9 };
static const double max_scale[3] = { 0.9, 0.9, 0.9 };

#define RANDOM_POINT_SIZE 4340   /* v4：外围轮廓密度 62%（7000 * 0.62） */
static const double random_scale_range[2] = { 3.5, 3.9 };
static const double random_point_maxvar = 0.2;

static const double mid_point_ignore = 0.95;

static const double camera_close_plane = 0.1;
static const double camera_position[3] = { 0.0, -2.0, 0.0 };

static const double hue = 0.92;
static const int    color_strength = 255;

/* ---- 七色粉紫环：深粉 / 热粉 / 浅粉 / 浅珊瑚 / 紫罗兰 / 紫红 / 中紫红 ---- */
#define HUE_RES 128
#define LVL_N   40
static const double x_stretch = 1.18;
static const double y_stretch = 1.20;

static const unsigned char color_ring[7][3] = {
    { 255,  20, 147 },   /* 深粉 */
    { 255, 105, 180 },   /* 热粉 */
    { 255, 182, 193 },   /* 浅粉 */
    { 255, 196, 186 },   /* 浅珊瑚 */
    { 238, 130, 238 },   /* 紫罗兰 */
    { 218, 112, 214 },   /* 紫红 */
    { 199,  21, 133 }    /* 中等紫罗兰红 */
};

/* 七色在粒子层上的抽样权重：深粉 热粉 浅粉 珊瑚 紫罗兰 紫红 中紫红 */
static const int ring_w[7] = { 18, 18, 12, 8, 18, 16, 10 };

/* 底色：按亮度走的单色粉紫渐变（暗紫红 → 热粉 → 浅粉 → 近白） */
static const double stops1[9][4] = {
    { 0.000,   0,   0,   0 },
    { 0.045,  92,   6,  62 },
    { 0.160, 199,  21, 133 },
    { 0.360, 218, 112, 214 },
    { 0.620, 255, 105, 180 },
    { 0.950, 255,  20, 147 },
    { 1.350, 255, 150, 190 },
    { 1.700, 255, 182, 193 },
    { 2.440, 255, 214, 226 }
};

static const int total_frames = 30;
static const int frame_delay_ms = 50;

static double g_points[FIXED_POINT_SIZE][3];
static double g_rand[RANDOM_POINT_SIZE][3];
static double g_norm[RANDOM_POINT_SIZE];
static double g_strength[CH][CW];
static unsigned char g_lut2[LVL_N * HUE_RES * 3];
static unsigned char g_lut1[LVL_N][3];
static unsigned char g_pt_col[FIXED_POINT_SIZE];
static unsigned char g_hue_map[CH][CW];
static unsigned char g_bgr[CW * CH * 3];
static double g_blurTmp[CH][CW];

static int g_frame = 0;

/* ============================ math helpers ============================ */

static double heart_func(double x, double y, double z, double scale)
{
    double half = scale / 2.0;
    double t;
    x = x * scale - half;
    y = y * scale - half;
    z = z * scale - half;
    t = x * x + 9.0 / 4.0 * (y * y) + z * z - 1.0;
    return t * t * t - (x * x) * (z * z * z) - 9.0 / 200.0 * (y * y) * (z * z * z);
}

static void lerp_vector(const double *a, const double *b, double ratio, double *result)
{
    int i;
    for (i = 0; i < 3; i++)
        result[i] = a[i] + (b[i] - a[i]) * ratio;
}

static double lerp_float(double a, double b, double ratio)
{
    return a + (b - a) * ratio;
}

static double distance3(const double *p)
{
    return sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
}

static double rnd01(void)
{
    return (double)rand() / ((double)RAND_MAX + 1.0);
}

static double inside_rand(double tense)
{
    double x = rnd01();
    if (x <= 0.0) x = 1e-12;
    return -tense * log(x);
}

static double normalvariate(double mean, double var)
{
    double u1, u2, z;
    do { u1 = rnd01(); } while (u1 <= 1e-12);
    u2 = rnd01();
    z = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    return mean + var * z;
}

static void hsv_to_rgb(double h, double s, double v, double *r, double *g, double *b)
{
    double hh, frac, p, q, t;
    int i;

    if (s == 0.0) { *r = *g = *b = v; return; }

    hh = h * 6.0;
    if (hh >= 6.0) hh = 0.0;
    i = (int)floor(hh);
    frac = hh - i;
    p = v * (1.0 - s);
    q = v * (1.0 - s * frac);
    t = v * (1.0 - s * (1.0 - frac));

    switch (i) {
        case 0: *r = v; *g = t; *b = p; break;
        case 1: *r = q; *g = v; *b = p; break;
        case 2: *r = p; *g = v; *b = t; break;
        case 3: *r = p; *g = q; *b = v; break;
        case 4: *r = t; *g = p; *b = v; break;
        default:*r = v; *g = p; *b = q; break;
    }
}

static void get_color(double strength, int *rgb)
{
    double r, g, b, rr, gg, bb, v, sat;

    if (strength >= 1.0) {
        v = 1.0;
        sat = 1.0 - 0.45 * (strength - 1.0);
        if (sat < 0.58) sat = 0.58;
    } else {
        v = strength;
        sat = 1.0;
    }
    hsv_to_rgb(hue, sat, v, &r, &g, &b);

    rr = r * 256.0;
    gg = g * 256.0;
    bb = b * 256.0;
    rgb[0] = (int)(rr < 255.0 ? rr : 255.0);
    rgb[1] = (int)(gg < 255.0 ? gg : 255.0);
    rgb[2] = (int)(bb < 255.0 ? bb : 255.0);
}

static void init_ring_lut(void)
{
    int l, h, k;

    for (l = 0; l < LVL_N; l++) {
        double s = (double)l / 16.0;
        double v = s > 1.0 ? 1.0 : pow(s, 0.50);
        double whiten = s > 0.90 ? (s - 0.90) * 0.50 : 0.0;
        if (whiten > 0.50) whiten = 0.50;

        for (h = 0; h < HUE_RES; h++) {
            double f = (double)h / HUE_RES * 7.0;
            int i0 = (int)f;
            double t = f - i0;
            const unsigned char *c0 = color_ring[i0 % 7];
            const unsigned char *c1 = color_ring[(i0 + 1) % 7];

            for (k = 0; k < 3; k++) {
                double c = c0[k] + (c1[k] - c0[k]) * t;
                c = (c + (255.0 - c) * whiten) * v;
                if (c > 255.0) c = 255.0;
                if (c < 0.0) c = 0.0;
                g_lut2[(l * HUE_RES + h) * 3 + k] = (unsigned char)c;
            }
        }
    }
}

/* 底色 LUT：强度直接映射到单色粉紫渐变，保证过渡连续、不出现分块 */
static void init_base_lut(void)
{
    int l, i, k;

    for (l = 0; l < LVL_N; l++) {
        double s = (double)l / 16.0;
        double c[3];

        for (k = 0; k < 3; k++) c[k] = stops1[8][k + 1];

        for (i = 1; i < 9; i++) {
            if (s <= stops1[i][0]) {
                double t = (s - stops1[i - 1][0]) / (stops1[i][0] - stops1[i - 1][0]);
                for (k = 0; k < 3; k++)
                    c[k] = stops1[i - 1][k + 1] + (stops1[i][k + 1] - stops1[i - 1][k + 1]) * t;
                break;
            }
        }
        for (k = 0; k < 3; k++) {
            if (c[k] < 0.0) c[k] = 0.0;
            if (c[k] > 255.0) c[k] = 255.0;
            g_lut1[l][k] = (unsigned char)c[k];
        }
    }
}

/* 每个粒子的颜色：按 ring_w 权重抽七色之一，打散分布 */
static void build_point_colors(void)
{
    int i, j;

    for (i = 0; i < FIXED_POINT_SIZE; i++) {
        int r = rand() % 100, acc = 0;
        for (j = 0; j < 7; j++) {
            acc += ring_w[j];
            if (r < acc) break;
        }
        if (j > 6) j = 6;
        g_pt_col[i] = (unsigned char)j;
    }
}

/* 低频正弦叠加出空间色相图，让紫/粉/浅粉在心上交错成云状斑块 */
static void build_hue_map(void)
{
    int x, y;
    double *wx = (double *)malloc(sizeof(double) * CW);

    if (!wx) return;
    for (x = 0; x < CW; x++)
        wx[x] = sin(x * 0.0183 - 1.2) * 0.40 + sin(x * 0.0091 + 0.5) * 0.26;

    for (y = 0; y < CH; y++) {
        double wy = sin(y * 0.0205 + 0.9) * 0.44 + sin(y * 0.0087 - 2.1) * 0.28;
        for (x = 0; x < CW; x++) {
            double w = wx[x] + wy;
            double u = (w + 1.4) / 2.8;
            if (u < 0.0) u = 0.0;
            if (u > 0.999) u = 0.999;
            g_hue_map[y][x] = (unsigned char)((int)(u * HUE_RES));
        }
    }
    free(wx);
}

/* ========================= point generation ========================= */

static void gen_points(void)
{
    int index = 0;

    while (index < FIXED_POINT_SIZE) {
        double x = rnd01();
        double y = rnd01();
        double z = rnd01();
        double mheartValue, mid_ignore, heartValue, sheartValue;
        double sz, len, k, newY, rheartValue, dist;

        mheartValue = heart_func(x, 0.5, z, fixed_scale_range[1]);
        mid_ignore = rnd01();
        if (mheartValue < 0 && mid_ignore < mid_point_ignore)
            continue;

        heartValue = heart_func(x, y, z, fixed_scale_range[0]);
        sz = z - 0.01;
        sheartValue = heart_func(x, y, sz, fixed_scale_range[1]);

        if (!(heartValue < 0 && sheartValue > 0))
            continue;

        g_points[index][0] = x - 0.5;
        g_points[index][1] = y - 0.5;
        g_points[index][2] = z - 0.5;

        len = 0.7;
        k = 1.0 - len * inside_rand(0.2);
        g_points[index][0] *= k;
        g_points[index][1] *= k;
        g_points[index][2] *= k;

        newY = rnd01() - 0.5;
        rheartValue = heart_func(g_points[index][0] + 0.5, newY + 0.5,
                                 g_points[index][2] + 0.5, fixed_scale_range[0]);
        if (rheartValue > 0)
            continue;

        g_points[index][1] = newY;

        dist = distance3(g_points[index]);
        if (dist < 0.12)
            continue;

        index++;
    }
}

static double g_randBase[RANDOM_POINT_SIZE][3];

/* Rejection sampling is expensive, so the shell points are built once.
   Each frame only jitters them, which looks the same but costs ~1 ms. */
static void init_rand_points(void)
{
    int index = 0;

    while (index < RANDOM_POINT_SIZE) {
        double x = rnd01();
        double y = rnd01();
        double z = rnd01();
        double mheartValue, mid_ignore, heartValue, sheartValue;
        double dist, len, k;

        mheartValue = heart_func(x, 0.5, z, random_scale_range[1]);
        mid_ignore = rnd01();
        if (mheartValue < 0 && mid_ignore < mid_point_ignore)
            continue;

        heartValue = heart_func(x, y, z, random_scale_range[0]);
        sheartValue = heart_func(x, y, z, random_scale_range[1]);

        if (!(heartValue < 0 && sheartValue > 0))
            continue;

        g_randBase[index][0] = x - 0.5;
        g_randBase[index][1] = y - 0.5;
        g_randBase[index][2] = z - 0.5;

        dist = distance3(g_randBase[index]);
        if (dist < 0.12)
            continue;

        len = 0.7;
        k = 1.0 - len * inside_rand(0.2);
        g_randBase[index][0] *= k;
        g_randBase[index][1] *= k;
        g_randBase[index][2] *= k;
        index++;
    }

    for (index = 0; index < RANDOM_POINT_SIZE; index++)
        g_norm[index] = normalvariate(0.0, 1.0);
}

static void jitter_rand_points(double ratio)
{
    int i;
    double var = random_point_maxvar * ratio;

    for (i = 0; i < RANDOM_POINT_SIZE; i++) {
        double randScale = 1.0 + var * g_norm[i];
        g_rand[i][0] = g_randBase[i][0] * randScale;
        g_rand[i][1] = g_randBase[i][1] * randScale;
        g_rand[i][2] = g_randBase[i][2] * randScale;
    }
}

/* ============================ projection ============================ */

/*
 * World -> camera local -> camera space -> screen.
 * NOTE the sign on the vertical axis: sy = center + cz*ratioy.
 * The original code used H-(center+y*ratio), which mirrored the heart
 * vertically. With that one flip removed the tip points down.
 */
static void project_point(const double *wp, int *sx, int *sy)
{
    double cl[3];
    double cx, cz;

    cl[0] = wp[0] - camera_position[0];
    cl[1] = wp[1] - camera_position[1];
    cl[2] = wp[2] - camera_position[2];

    if (cl[1] < 1e-6) cl[1] = 1e-6;

    cx = cl[0] * (camera_close_plane / cl[1]);
    cz = -cl[2] * (camera_close_plane / cl[1]);

    *sx = (int)(CW / 2.0 + cx * (CW / world_width) * 1.12 * x_stretch);
    *sy = (int)(CH / 2.0 + cz * (CH / world_heigth) * y_stretch) + 30;
}

/* ============================= drawing ============================= */

static void splat(int x, int y)
{
    if (x < 0 || x >= CW || y < 0 || y >= CH)
        return;
    g_strength[y][x] += (double)color_strength / 255.0;
}

static void draw_point(const double *wp)
{
    int sx, sy, draw_size;

    project_point(wp, &sx, &sy);

    draw_size = 2;

    splat(sx, sy);
    if (draw_size >= 2) splat(sx + 1, sy + 1);
    if (draw_size >= 3) splat(sx + 1, sy);
    if (draw_size >= 4) splat(sx, sy + 1);
}

static void blur_buffer(double *buf, int w, int h, double sigma)
{
    int radius = (int)(4.0 * sigma + 0.5);
    int size = 2 * radius + 1;
    double *kernel = (double *)malloc(sizeof(double) * size);
    int *ix = (int *)malloc(sizeof(int) * w * size);
    int *iy = (int *)malloc(sizeof(int) * h * size);
    double sum = 0.0;
    int i, x, y, k;

    if (!kernel || !ix || !iy) { free(kernel); free(ix); free(iy); return; }

    for (i = -radius; i <= radius; i++) {
        double v = exp(-(i * i) / (2.0 * sigma * sigma));
        kernel[i + radius] = v;
        sum += v;
    }
    for (i = 0; i < size; i++) kernel[i] /= sum;

    for (x = 0; x < w; x++) {
        for (k = -radius; k <= radius; k++) {
            int xx = x + k;
            if (xx < 0) xx = -xx - 1;
            if (xx >= w) xx = 2 * w - xx - 1;
            if (xx < 0) xx = 0;
            if (xx >= w) xx = w - 1;
            ix[x * size + (k + radius)] = xx;
        }
    }
    for (y = 0; y < h; y++) {
        for (k = -radius; k <= radius; k++) {
            int yy = y + k;
            if (yy < 0) yy = -yy - 1;
            if (yy >= h) yy = 2 * h - yy - 1;
            if (yy < 0) yy = 0;
            if (yy >= h) yy = h - 1;
            iy[y * size + (k + radius)] = yy;
        }
    }

    for (y = 0; y < h; y++) {
        const double *row = buf + y * w;
        double *tmp = g_blurTmp[y];
        for (x = 0; x < w; x++) {
            double acc = 0.0;
            const int *ip = ix + x * size;
            for (k = 0; k < size; k++)
                acc += row[ip[k]] * kernel[k];
            tmp[x] = acc;
        }
    }
    for (y = 0; y < h; y++) {
        const int *ip = iy + y * size;
        for (x = 0; x < w; x++) {
            double acc = 0.0;
            for (k = 0; k < size; k++)
                acc += g_blurTmp[ip[k]][x] * kernel[k];
            buf[y * w + x] = acc;
        }
    }

    free(kernel);
    free(ix);
    free(iy);
}



/* ============================ frame logic ============================ */


/* ============================ sparks ============================ */
/* 在粉色心形基底之上叠加向外扩散的彩色像素点：白 / 粉 / 红 / 少量橙 */

#define SPARK_COUNT 460

typedef struct {
    double p[3];
    double r0;      /* 起始半径系数：靠心内部 */
    double r1;      /* 终止半径系数：飞出心壳外 */
    double phase;
    int    color;
    int    size;
} Spark;

static Spark g_sparks[SPARK_COUNT];

static void init_sparks(void)
{
    int i, k, r, c;

    for (i = 0; i < SPARK_COUNT; i++) {
        r = rand() % FIXED_POINT_SIZE;
        for (k = 0; k < 3; k++)
            g_sparks[i].p[k] = g_points[r][k] * (0.90 + rnd01() * 0.30);
        g_sparks[i].r0    = 0.20 + rnd01() * 0.40;   /* 从心内部出发 */
        g_sparks[i].r1    = 1.15 + rnd01() * 0.50;   /* 飞到心外散开 */
        g_sparks[i].phase = rnd01();
        c = rand() % 100;
        if (c < 32)      g_sparks[i].color = 0;   /* 白 */
        else if (c < 50) g_sparks[i].color = 1;   /* 热粉 */
        else if (c < 64) g_sparks[i].color = 2;   /* 深粉 */
        else if (c < 75) g_sparks[i].color = 3;   /* 紫红 */
        else if (c < 84) g_sparks[i].color = 4;   /* 浅粉 */
        else if (c < 91) g_sparks[i].color = 5;   /* 紫罗兰 */
        else if (c < 96) g_sparks[i].color = 6;   /* 中等紫罗兰红 */
        else              g_sparks[i].color = 7;   /* 浅珊瑚 */
        g_sparks[i].size = (g_sparks[i].color == 0) ? 2 : (1 + (rand() % 2));
    }
}

static void put_block(int x, int y, int size, int r, int g, int b)
{
    int dx, dy;

    for (dy = 0; dy < size; dy++) {
        int yy = y + dy;
        unsigned char *prow;
        if (yy < 0 || yy >= CH) continue;
        prow = g_bgr + (size_t)yy * CW * 3;
        for (dx = 0; dx < size; dx++) {
            int xx = x + dx;
            unsigned char *p;
            if (xx < 0 || xx >= CW) continue;
            p = prow + xx * 3;
            p[0] = (unsigned char)b;
            p[1] = (unsigned char)g;
            p[2] = (unsigned char)r;
        }
    }
}

static void draw_sparks(void)
{
    static const int COL[8][3] = {
        { 255, 255, 255 },   /* 白 */
        { 255, 105, 180 },   /* 热粉 */
        { 255,  20, 147 },   /* 深粉 */
        { 218, 112, 214 },   /* 紫红 */
        { 255, 182, 193 },   /* 浅粉 */
        { 238, 130, 238 },   /* 紫罗兰 */
        { 199,  21, 133 },   /* 中等紫罗兰红 */
        { 255, 196, 186 }    /* 浅珊瑚 */
    };
    int i, k, sx, sy, c, r, g, b;
    double ti, grow, fade, pos[3];

    for (i = 0; i < SPARK_COUNT; i++) {
        ti = (double)g_frame / (double)total_frames + g_sparks[i].phase;
        ti = ti - (int)ti;
        /* 从心内部沿原位方向一路飞到心外 */
        grow = g_sparks[i].r0 + (g_sparks[i].r1 - g_sparks[i].r0) * ti;
        for (k = 0; k < 3; k++)
            pos[k] = g_sparks[i].p[k] * grow;

        project_point(pos, &sx, &sy);
        if (sx < 0 || sx >= CW || sy < 0 || sy >= CH) continue;

        c = g_sparks[i].color;
        fade = 1.0 - 0.55 * ti;
        if (c == 0) fade = 1.0 - 0.20 * ti;   /* 白点慢一点变暗 */
        r = (int)(COL[c][0] * fade);
        g = (int)(COL[c][1] * fade);
        b = (int)(COL[c][2] * fade);
        put_block(sx, sy, g_sparks[i].size, r, g, b);

        /* 白点与红点带一段短拖尾，表示从中心射出的方向 */
        if (c == 0 || c == 2) {
            double g2 = grow - 0.07;
            if (g2 > 0.10) {
                int sx2, sy2;
                for (k = 0; k < 3; k++)
                    pos[k] = g_sparks[i].p[k] * g2;
                project_point(pos, &sx2, &sy2);
                if (sx2 >= 0 && sx2 < CW && sy2 >= 0 && sy2 < CH)
                    put_block(sx2, sy2, 1, r / 2, g / 2, b / 2);
            }
        }
    }
}
/* 锐利粒子层：把原始点以纯色重新点一遍，叠在辉光上，恢复颗粒感 */
static void draw_sharp_points(double ratio)
{
    int i, k, sx, sy;
    double point[3];

    for (i = 0; i < FIXED_POINT_SIZE; i++) {
        double dist, sphere_scale, blend;

        /* 内侧颗粒密度 72%：按确定性散列抽稀，避免逐帧闪烁 */
        if ((i * 37) % 100 >= 72) continue;

        for (k = 0; k < 3; k++) point[k] = g_points[i][k] * min_scale[k];

        dist = distance3(point);
        sphere_scale = 0.4 / (dist > 1e-6 ? dist : 1e-6);
        blend = lerp_float(0.9, sphere_scale, ratio * 0.3);
        for (k = 0; k < 3; k++) point[k] *= blend;

        project_point(point, &sx, &sy);
        if (sx < 0 || sx >= CW || sy < 0 || sy >= CH) continue;

        {
            const unsigned char *c = color_ring[g_pt_col[i]];
            unsigned char *p = g_bgr + ((size_t)sy * CW + sx) * 3;

            p[0] = c[2]; p[1] = c[1]; p[2] = c[0];
            if (sx + 1 < CW) { p[3] = c[2]; p[4] = c[1]; p[5] = c[0]; }
            if (sy + 1 < CH) {
                unsigned char *q = p + (size_t)CW * 3;
                q[0] = c[2]; q[1] = c[1]; q[2] = c[0];
            }
        }
    }
}

static void paint_frame(double ratio, double randratio)
{
    int i;
    double scaled[3];
    double point[3];

    memset(g_strength, 0, sizeof(g_strength));

    lerp_vector(min_scale, max_scale, ratio, scaled);
    for (i = 0; i < FIXED_POINT_SIZE; i++) {
        double dist, radius, sphere_scale, blend;
        int k;

        for (k = 0; k < 3; k++) point[k] = g_points[i][k] * scaled[k];

        dist = distance3(point);
        radius = 0.4;
        sphere_scale = radius / (dist > 1e-6 ? dist : 1e-6);
        blend = lerp_float(0.9, sphere_scale, ratio * 0.3);
        for (k = 0; k < 3; k++) point[k] *= blend;

        draw_point(point);
    }

    jitter_rand_points(randratio);
    for (i = 0; i < RANDOM_POINT_SIZE; i++)
        draw_point(g_rand[i]);

    blur_buffer(&g_strength[0][0], CW, CH, 0.55);


    {
        int x2, y2;
        for (y2 = 0; y2 < CH; y2++) {
            const double *row = g_strength[y2];
            unsigned char *p = g_bgr + (size_t)y2 * CW * 3;
            for (x2 = 0; x2 < CW; x2++) {
                double sv = row[x2];
                if (sv < 0.05) {
                    p[0] = p[1] = p[2] = 0;
                } else {
                    int lv = (int)(sv * 16.0);
                    const unsigned char *c;
                    if (lv > LVL_N - 1) lv = LVL_N - 1;
                    c = g_lut1[lv];
                    p[0] = c[2];
                    p[1] = c[1];
                    p[2] = c[0];
                }
                p += 3;
            }
        }
    }

    draw_sharp_points(ratio);

    draw_sparks();

    beginPaint();
    drawBGRBuffer(g_bgr, CW, CH);
    endPaint();

}


static void on_timer(int id)
{
    double frame_ratio, ratio, randratio;

    (void)id;

    frame_ratio = (double)g_frame / (double)(total_frames - 1);
    frame_ratio = frame_ratio * frame_ratio;
    ratio = sin(frame_ratio * M_PI) * 0.743144;
    randratio = sin(frame_ratio * M_PI * 2.0 + total_frames / 2.0);

    paint_frame(ratio, randratio);

    g_frame++;
    if (g_frame >= total_frames)
        g_frame = 0;

}

/* ============================== setup ============================== */

static void load_or_build_points(void)
{
    FILE *fp = fopen("temp.txt", "r");
    int i;

    if (fp) {
        for (i = 0; i < FIXED_POINT_SIZE; i++) {
            if (fscanf(fp, "%lf %lf %lf",
                       &g_points[i][0], &g_points[i][1], &g_points[i][2]) != 3)
                break;
        }
        fclose(fp);
        if (i == FIXED_POINT_SIZE)
            return;
    }

    gen_points();

    fp = fopen("temp.txt", "w");
    if (fp) {
        for (i = 0; i < FIXED_POINT_SIZE; i++)
            fprintf(fp, "%.18g %.18g %.18g\n",
                    g_points[i][0], g_points[i][1], g_points[i][2]);
        fclose(fp);
    }
}

int Setup(void)
{
    srand((unsigned)GetTickCount());

    load_or_build_points();
    init_rand_points();

    init_sparks();

    initWindow("Heart 3D", 100, 60, CW, CH);
    init_ring_lut();
    init_base_lut();
    build_point_colors();
    build_hue_map();

    paint_frame(0.0, 0.0);

    registerTimerEvent(on_timer);
    startTimer(0, frame_delay_ms);

    return 0;
}
