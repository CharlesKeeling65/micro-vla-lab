#ifndef ARDUINO
#include "selfcheck.h"
#include <stdio.h>

void app_main(void) {
    printf("SO-101 simulation fixture. No motor outputs.\n");
    for (uint32_t command = 0; command < 2; ++command) {
        float error;
        const int result = check_fixture(command, &error);
        printf("case=%u status=%d max_abs_err=%.9f\n", (unsigned)command, result, (double)error);
        fflush(stdout);
    }
}
#endif
