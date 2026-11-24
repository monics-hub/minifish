#include "bitboard.h"
#include "incbin.h"
#include "position.h"
#include "nnue.h"

#include <string.h>
#include <stdio.h>

// Ternary feature transformer: adding an input column means accumulator += (+1 bits)
// and accumulator -= (-1 bits). With AVX2 each 16-bit mask chunk is expanded to 16
// int16 lanes of 0 / -1 (broadcast, AND with a bit table, compare equal to the bit
// table), so adding a column is acc = acc - plus + minus (subtracting -1 adds one).

INLINE const uint16_t* NNUEcolumn(Square kingSq, Color pov, Piece pc, Square sq) {
  // horizontally mirror if POV king is on right side of the board (EFGH files)
  if ((kingSq % 8) > 3)
    sq = (Square)((int)sq ^ 7);
  return NNUE.columns[pov != color_of(pc)][type_of_p(pc) - 1][relative_square(pov, sq)][0];
}

#if defined(__AVX2__)

static inline __m256i expand_mask(uint16_t bits, __m256i bitTable) {
  __m256i v = _mm256_and_si256(_mm256_set1_epi16((short)bits), bitTable);
  return _mm256_cmpeq_epi16(v, bitTable);       // -1 where the bit is set, 0 elsewhere
}

#define BIT_TABLE _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, \
                                    16384, (short)32768)

// acc = prev + sum(cols added) - sum(cols removed), all chunks
static inline void apply_columns(int16_t *acc, const int16_t *prev,
                                 const uint16_t **add, int nAdd, const uint16_t **sub, int nSub) {
  const __m256i bitTable = BIT_TABLE;
  __m256i *vAcc = (__m256i *)acc;
  const __m256i *vPrev = (const __m256i *)prev;
  for (int c = 0; c < HIDDEN_CHUNKS; ++c) {
    __m256i v = vPrev[c];
    for (int k = 0; k < nAdd; ++k) {
      v = _mm256_sub_epi16(v, expand_mask(add[k][c], bitTable));
      v = _mm256_add_epi16(v, expand_mask(add[k][HIDDEN_CHUNKS + c], bitTable));
    }
    for (int k = 0; k < nSub; ++k) {
      v = _mm256_add_epi16(v, expand_mask(sub[k][c], bitTable));
      v = _mm256_sub_epi16(v, expand_mask(sub[k][HIDDEN_CHUNKS + c], bitTable));
    }
    vAcc[c] = v;
  }
}

#else  // portable fallback

static inline void apply_columns(int16_t *acc, const int16_t *prev,
                                 const uint16_t **add, int nAdd, const uint16_t **sub, int nSub) {
  for (int i = 0; i < HIDDEN_WIDTH; ++i) {
    int c = i / 16, b = i % 16, v = prev[i];
    for (int k = 0; k < nAdd; ++k)
      v += ((add[k][c] >> b) & 1) - ((add[k][HIDDEN_CHUNKS + c] >> b) & 1);
    for (int k = 0; k < nSub; ++k)
      v -= ((sub[k][c] >> b) & 1) - ((sub[k][HIDDEN_CHUNKS + c] >> b) & 1);
    acc[i] = (int16_t)v;
  }
}

#endif

void nnue_accumulator_refresh(NNUEAccumulator *accumulator, const Position *pos, Color pov) {
  Square povKingSq = square_of(pov == WHITE ? WHITE : BLACK, KING);
  const uint16_t *cols[32];
  int n = 0;
  for (Bitboard b = pieces(); b; ) {
    Square sq = pop_lsb(&b);
    cols[n++] = NNUEcolumn(povKingSq, pov, piece_on(sq), sq);
  }
  apply_columns(accumulator->colors[pov], NNUE.featureTransformerBiases, cols, n, NULL, 0);
}

void nnue_accumulator_update(
  NNUEAccumulator *accumulator, Square whiteKingSq, Square blackKingSq, Color side, DirtyPieces* dp,
  NNUEAccumulator *prevAccumulator)
{
  Square povKingSq = side == WHITE ? whiteKingSq : blackKingSq;
  const uint16_t *add[2], *sub[2];
  int nAdd = 1, nSub = 1;
  add[0] = NNUEcolumn(povKingSq, side, dp->add0.pc, dp->add0.sq);   // piece arrives
  sub[0] = NNUEcolumn(povKingSq, side, dp->sub0.pc, dp->sub0.sq);   // piece leaves

  if (dp->type == DP_CAPTURE)                                       // captured piece disappears
    sub[nSub++] = NNUEcolumn(povKingSq, side, dp->sub1.pc, dp->sub1.sq);
  else if (unlikely(dp->type == DP_CASTLING)) {                     // rook moves too
    sub[nSub++] = NNUEcolumn(povKingSq, side, dp->sub1.pc, dp->sub1.sq);
    add[nAdd++] = NNUEcolumn(povKingSq, side, dp->add1.pc, dp->add1.sq);
  }
  apply_columns(accumulator->colors[side], prevAccumulator->colors[side], add, nAdd, sub, nSub);
}

Value nnue_evaluate(NNUEAccumulator *accumulator, Color sideToMove) {
  const vector* acc[2] = { (const vector*) accumulator->colors[sideToMove],
                           (const vector*) accumulator->colors[!sideToMove] };
  const vector* ceiling = (const vector*) NNUE.ceiling;
  const vector vZero = vector_setzero();
  const int perVector = sizeof(vector) / sizeof(int16_t);
  vector sum = vector_setzero();

  for (int side = 0; side < 2; ++side) {
    const vector* w = (const vector*) &NNUE.outputWeights[side * HIDDEN_WIDTH];
    for (int i = 0; i < HIDDEN_WIDTH / perVector; ++i) {
      vector v = min_epi16(max_epi16(acc[side][i], vZero), ceiling[i]);   // CReLU with ceiling T_i
      if (NNUE.screlu)
        sum = add_epi32(sum, madd_epi16(mullo_epi16(v, w[i]), v));       // q * c^2  (|q*c| < 2^15)
      else
        sum = add_epi32(sum, madd_epi16(v, w[i]));                        // q * c
    }
  }
  // horizontal sum in 64 bits: up to 2*HL terms of 127 * 255^2 do not fit in int32
  int32_t lanes[sizeof(vector) / sizeof(int32_t)];
  memcpy(lanes, &sum, sizeof(lanes));
  int64_t total = NNUE.outputBias;
  for (unsigned k = 0; k < sizeof(lanes) / sizeof(lanes[0]); ++k)
    total += lanes[k];
  return (Value)((total * NNUE.outputMul) >> NNUE.outputShift);
}
