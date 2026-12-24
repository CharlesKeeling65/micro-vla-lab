/* Inference only. No bus, actuator, camera, networking or motion library. */
#include "pick.h"
#include "model_data.h"
#include <math.h>
#include <stddef.h>

int pick_begin(PickFrame *state, uint32_t command) {
    if (!state || command > 1) return -1;
    *state = (PickFrame){.command = command};
    return 0;
}

/* Compensated sums stabilize the spatial softmax reduction on a float CPU. */
static inline void add(PickFrame *s, uint32_t i, float x) {
    const float adjusted = x - s->rounding[i];
    const float total = s->sum[i] + adjusted;
    s->rounding[i] = (total - s->sum[i]) - adjusted;
    s->sum[i] = total;
}

int pick_pixel(PickFrame *s, uint16_t rgb444) {
    if (!s || s->seen >= PICK_PIXELS || rgb444 >= 4096 || s->command > 1) return -1;
    const float w = pick_lut[s->command * 4096 + rgb444];
    const uint32_t y = s->seen / PICK_SIDE;
    const uint32_t x = s->seen % PICK_SIDE;
    add(s, 0, w);
    add(s, 1, w * ((float)(2*x) - (PICK_SIDE - 1)));
    add(s, 2, w * ((float)(2*y) - (PICK_SIDE - 1)));
    ++s->seen;
    return 0;
}

static void layer(const float *x, const float *w, const float *b, float *out,
                  uint32_t width, uint32_t size, int activation) {
    for (uint32_t i = 0; i < size; ++i) {
        float z = b[i];
        for (uint32_t j = 0; j < width; ++j) z += x[j] * w[i * width + j];
        out[i] = activation ? tanhf(z) : z;
    }
}

int pick_end(const PickFrame *s, float out[PICK_OUTPUTS]) {
    if (!s || !out || s->seen != PICK_PIXELS || s->command > 1 ||
        !isfinite(s->sum[0]) || !(s->sum[0] > 0)) return -1;
    const float scale = (PICK_SIDE - 1) * s->sum[0];
    const float point[2] = {s->sum[1] / scale, s->sum[2] / scale};
    float a[64], b[64];
    layer(point, pick_w1, pick_b1, a, 2, 64, 1);
    layer(a, pick_w2, pick_b2, b, 64, 64, 1);
    layer(b, pick_w3, pick_b3, out, 64, 9, 0);
    for (uint32_t i = 0; i < PICK_OUTPUTS; ++i) {
        out[i] = out[i] * pick_sigma[i] + pick_mu[i];
        if (!isfinite(out[i])) return -2;
    }
    return 0;
}

int pick_rgb(const uint8_t *rgb, uint32_t length, uint32_t command, float *output) {
    PickFrame frame;
    if (!rgb || !output || length != PICK_PIXELS * 3 || pick_begin(&frame, command)) return -1;
    for (uint32_t j = 0; j < length; j += 3) {
        const uint16_t code = ((rgb[j] >> 4) << 8) | ((rgb[j+1] >> 4) << 4) | (rgb[j+2] >> 4);
        if (pick_pixel(&frame, code)) return -1;
    }
    return pick_end(&frame, output);
}
