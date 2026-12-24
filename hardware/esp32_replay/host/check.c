#include "selfcheck.h"
#include <stdio.h>

int main(void) {
    PickFrame frame;
    float output[PICK_OUTPUTS];
    if (!pick_begin(&frame, 2) || pick_begin(&frame, 0) ||
        !pick_end(&frame, output) || !pick_pixel(&frame, 4096)) return 10;
    for (uint32_t i = 0; i < PICK_PIXELS; ++i) if (pick_pixel(&frame, 0)) return 11;
    if (!pick_pixel(&frame, 0) || pick_end(&frame, output)) return 12;
    for (uint32_t i = 0; i < 2; ++i) {
        float error;
        int code = check_fixture(i, &error);
        printf("case=%u status=%d max_abs_err=%.9g\n", (unsigned)i, code, (double)error);
        if (code) return code;
    }
    printf("accumulator_bytes=%zu\n", sizeof(PickFrame));
    return 0;
}
