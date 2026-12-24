#ifdef ARDUINO
// A read-only replay of one stored RGB frame. No physical robot interface.
#include <Arduino.h>
#include "selfcheck.h"

void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("SO-101 simulation fixture. No motor outputs.");
    for (uint32_t command = 0; command < 2; ++command) {
        float error;
        const uint32_t start = micros();
        const int rc = check_fixture(command, &error);
        const uint32_t elapsed = micros() - start;
        Serial.printf("case=%u status=%d max_abs_err=%.9f decode_and_check_us=%u\n",
                      (unsigned)command, rc, (double)error, (unsigned)elapsed);
    }
}

void loop() {
    delay(1000);
}
#endif
