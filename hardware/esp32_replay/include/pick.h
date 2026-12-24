#ifndef SO101_REPLAY_PICK_H
#define SO101_REPLAY_PICK_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Offline score check only. The nine floats are simulation labels, not servo inputs. */
#define PICK_SIDE 160
#define PICK_PIXELS (PICK_SIDE * PICK_SIDE)
#define PICK_OUTPUTS 9

/* command is 0 for red, 1 for blue. Packed RGB444 is 0x0RGB in raster order. */
typedef struct {
    float sum[3];
    float rounding[3];
    uint32_t seen;
    uint32_t command;
} PickFrame;

/* All methods return 0 on success. An incomplete frame is rejected. */
int pick_begin(PickFrame *state, uint32_t command);
int pick_pixel(PickFrame *state, uint16_t rgb444);
int pick_end(const PickFrame *state, float output[PICK_OUTPUTS]);
int pick_rgb(const uint8_t *rgb, uint32_t length, uint32_t command, float *output);

#ifdef __cplusplus
}
#endif
#endif
