#include "nnue.h"
#include "bitboard.h"
#include "incbin.h"
#include "position.h"

#include <string.h>
#include <stdio.h>
#include <stdlib.h>

// Bot B (sparsed_sherry/): 3:4 ternary feature transformer, file "WTS1" written by
// sparsed_sherry/train/sherry_export.py:
//   "WTS1" | u16 HL | u8 screlu | u8 0 | i32 bias | i32 mul | u8 shift | 3 pad
//   int16 T[HL] | int16 beta[HL] | int8 q[2*HL]
//   for pt (P N B R Q K), pov (ours, theirs), 4 consecutive squares (pawns: a2..h7 only),
//     for 8 consecutive neurons: 5 bytes = eight 5-bit codes, LSB first,
//     code = position of the zero (2 bits) | signs of the other three in square order << 2 (1 = -1)
// Each code goes through a 32-entry table to a +1 nibble and a -1 nibble, which are put
// into Bot A's per-column HL-bit masks: the rest of the engine (nnue_fast.c, incremental
// update, ceiling, output) is Bot A's, unchanged. Removed inputs (pawns on ranks 1/8)
// stay all-zero columns and are never used.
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
  const int hl = HIDDEN_WIDTH;
  if (gEmbeddedNNUESize < 20 + 6 * hl + 184 * hl / 8 * 5 || memcmp(d, "WTS1", 4) || (d[4] | d[5] << 8) != hl) {
    printf("info string network file does not match HIDDEN_WIDTH %d\n", hl);
    exit(1);
  }
  NNUE.screlu      = d[6];
  NNUE.outputBias  = rd32(d + 8);
  NNUE.outputMul   = rd32(d + 12);
  NNUE.outputShift = d[16];
  const unsigned char *p = d + 20;
  for (int i = 0; i < hl; i++) NNUE.ceiling[i] = rd16(p + 2 * i);
  p += 2 * hl;
  for (int i = 0; i < hl; i++) NNUE.featureTransformerBiases[i] = rd16(p + 2 * i);
  p += 2 * hl;
  for (int i = 0; i < 2 * hl; i++) NNUE.outputWeights[i] = (int8_t)p[i];
  p += 2 * hl;

  uint8_t plus[32], minus[32];                      // code -> +1 nibble, -1 nibble
  for (int code = 0; code < 32; code++) {
    plus[code] = minus[code] = 0;
    for (int j = 0, k = 2; j < 4; j++) {
      if (j == (code & 3)) continue;
      if (code >> k++ & 1) minus[code] |= (uint8_t)(1 << j);
      else                 plus[code]  |= (uint8_t)(1 << j);
    }
  }

  memset(NNUE.columns, 0, sizeof(NNUE.columns));
  for (int pt = 0; pt < 6; pt++)
    for (int pov = 0; pov < 2; pov++)
      for (int sq0 = pt ? 0 : 8; sq0 < (pt ? 64 : 56); sq0 += 4)
        for (int n0 = 0; n0 < hl; n0 += 8, p += 5) {
          uint64_t bits = 0;
          for (int k = 4; k >= 0; k--) bits = bits << 8 | p[k];
          for (int k = 0; k < 8; k++) {
            int code = (int)(bits >> (5 * k) & 31), n = n0 + k;
            uint16_t bit = (uint16_t)(1u << (n % 16));
            for (int j = 0; j < 4; j++) {
              if (plus[code] >> j & 1)  NNUE.columns[pov][pt][sq0 + j][0][n / 16] |= bit;
              if (minus[code] >> j & 1) NNUE.columns[pov][pt][sq0 + j][1][n / 16] |= bit;
            }
          }
        }
}
