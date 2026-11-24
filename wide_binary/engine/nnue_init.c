#include "nnue.h"
#include "bitboard.h"
#include "incbin.h"
#include "position.h"

#include <string.h>
#include <stdio.h>
#include <stdlib.h>

// Embedded network (wide_binary/train/botd_export.py, format "WTB1"):
//   "WTB1" | u16 W | u8 screlu | u8 layout | i32 bias | i32 mul | u8 shift | u8 F | 2 pad
//   int16 T[W/2] | int32 B[W/2] | int16 m[W] | int8 q[W]
//   u64 square masks of the +1 weights, [pt][pov][row]; layout 1 stores row 2i+1 as
//   (row 2i XOR row 2i+1)
INCBIN(EmbeddedNNUE, EvalFile);

struct NNUE NNUE;

static int32_t rd32(const unsigned char *p) {
  return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
}

static int16_t rd16(const unsigned char *p) {
  return (int16_t)(p[0] | p[1] << 8);
}

void nnue_init(void) {
  const unsigned char *d = gEmbeddedNNUEData;
  const int w = HIDDEN_WIDTH, h = MOTHER_WIDTH;
  if (gEmbeddedNNUESize < 20 + 6 * w + 96 * w || memcmp(d, "WTB1", 4) || (d[4] | d[5] << 8) != w) {
    printf("info string network file does not match HIDDEN_WIDTH %d\n", w);
    exit(1);
  }
  NNUE.screlu      = d[6];
  int layout       = d[7];
  NNUE.outputBias  = rd32(d + 8);
  NNUE.outputMul   = rd32(d + 12);
  NNUE.outputShift = d[16];
  NNUE.ftShift     = d[17];
  const unsigned char *p = d + 20;
  for (int i = 0; i < h; i++) NNUE.ceiling[i] = rd16(p + 2 * i);
  p += 2 * h;
  for (int i = 0; i < h; i++) NNUE.bias[i] = rd32(p + 4 * i);
  p += 4 * h;
  for (int j = 0; j < w; j++) NNUE.pairMul[j] = rd16(p + 2 * j);
  p += 2 * w;
  for (int j = 0; j < w; j++) NNUE.outputWeights[j] = (int8_t)p[j];
  p += w;

  memset(NNUE.columns, 0, sizeof(NNUE.columns));
  for (int pt = 0; pt < 6; pt++)
    for (int pov = 0; pov < 2; pov++) {
      uint64_t prev = 0;
      for (int j = 0; j < w; j++, p += 8) {
        uint64_t word = 0;
        for (int k = 7; k >= 0; k--) word = word << 8 | p[k];
        if (layout == 1 && (j & 1)) word ^= prev;        // stored as XOR with its partner row
        prev = word;
        for (int sq = 0; sq < 64; sq++)
          if (word >> sq & 1)
            NNUE.columns[pov][pt][sq][j / 16] |= (uint16_t)(1u << (j % 16));
      }
    }
}
