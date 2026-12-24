#ifndef SO101_REPLAY_CHECK_H
#define SO101_REPLAY_CHECK_H
#include "pick.h"
#include "fixture.h"
#include <math.h>

static int check_fixture(uint32_t command, float *maxerr) {
    PickFrame frame;
    float y[PICK_OUTPUTS];
    *maxerr = 0.0f;
    if (pick_begin(&frame, command)) return 1;
    for (uint32_t i = 0; i < sizeof(pick_rle) / sizeof(pick_rle[0]); i += 2) {
        for (uint32_t j = 0; j < pick_rle[i]; ++j)
            if (pick_pixel(&frame, pick_rle[i+1])) return 2;
    }
    if (pick_end(&frame, y)) return 3;
    for (uint32_t i = 0; i < PICK_OUTPUTS; ++i) {
        const float err = fabsf(y[i] - fixture_expected[command * PICK_OUTPUTS + i]);
        if (err > *maxerr) *maxerr = err;
    }
    return *maxerr > 0.00001f ? 4 : 0;
}
#endif
