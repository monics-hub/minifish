#include "nnue.h"
#include "bitboard.h"
#include "incbin.h"
#include "position.h"

#include <string.h>
#include <stdio.h>
#include <stdlib.h>

// Embedded network (wide_ternary/train/export.py, format "WTN1"):
//   "WTN1" | u16 HL | u8 screlu | u8 layout | i32 bias | i32 mul | u8 shift | 3 pad
//   int16 T[HL] | int16 beta[HL] | int8 q[2*HL]
//   u64 square masks: layout 0 = [pt][pov][sign][neuron], layout 1 = [pt][pov][neuron][sign],
//   layout 2 = [pt][pov][neuron] nonzero masks, then one sign bit per nonzero weight (1 = -1)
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
  if (gEmbeddedNNUESize < 20 + 6 * hl + 6 * 2 * hl * 8 || memcmp(d, "WTN1", 4) || (d[4] | d[5] << 8) != hl) {
    printf("info string network file does not match HIDDEN_WIDTH %d\n", hl);
    exit(1);
  }
  NNUE.screlu      = d[6];
  int layout       = d[7];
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

  memset(NNUE.columns, 0, sizeof(NNUE.columns));
  const unsigned char *signs = p + 6 * 2 * hl * 8;   // layout 2: sign bit stream
  size_t signBit = 0;
  for (int pt = 0; pt < 6; pt++)
    for (int pov = 0; pov < 2; pov++)
      for (int a = 0; a < (layout == 2 ? 1 : 2) * hl; a++) {
        int sign   = layout == 1 ? a & 1 : a / hl;
        int neuron = layout == 1 ? a / 2 : a % hl;
        uint64_t word = 0;
        for (int k = 7; k >= 0; k--) word = word << 8 | p[k];
        p += 8;
        for (int sq = 0; sq < 64; sq++)
          if (word >> sq & 1) {
            if (layout == 2) {
              sign = signs[signBit >> 3] >> (signBit & 7) & 1;
              signBit++;
            }
            NNUE.columns[pov][pt][sq][sign][neuron / 16] |= (uint16_t)(1u << (neuron % 16));
          }
      }
}
