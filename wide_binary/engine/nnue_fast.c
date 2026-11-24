#include "bitboard.h"
#include "incbin.h"
#include "position.h"
#include "nnue.h"

#include <string.h>
#include <stdio.h>

// Binary feature transformer: every weight is +1 (bit set) or -1 (bit clear), so adding an
// input column is acc += 2 * bit - 1. With AVX2 a 16-bit mask chunk is expanded to 16 lanes
// of 0 / -1 (x), and acc = acc - 2x - 1 per added column, acc + 2x + 1 per removed one: the
// constant is applied once (nSub - nAdd). One mask per column (Bot A's kernel needs two).

INLINE const uint16_t* NNUEcolumn(Square kingSq, Color pov, Piece pc, Square sq) {
  // horizontally mirror if POV king is on right side of the board (EFGH files)
  if ((kingSq % 8) > 3)
    sq = (Square)((int)sq ^ 7);
  return NNUE.columns[pov != color_of(pc)][type_of_p(pc) - 1][relative_square(pov, sq)];
}

static _Alignas(32) const int16_t Zero[HIDDEN_WIDTH];

#if defined(__AVX2__)

static inline __m256i expand_mask(uint16_t bits, __m256i bitTable) {
  __m256i v = _mm256_and_si256(_mm256_set1_epi16((short)bits), bitTable);
  return _mm256_cmpeq_epi16(v, bitTable);       // -1 where the bit is set, 0 elsewhere
}

#define BIT_TABLE _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, \
                                    16384, (short)32768)

static inline void apply_columns(int16_t *acc, const int16_t *prev,
                                 const uint16_t **add, int nAdd, const uint16_t **sub, int nSub) {
  const __m256i bitTable = BIT_TABLE;
  const __m256i base = _mm256_set1_epi16((short)(nSub - nAdd));
  __m256i *vAcc = (__m256i *)acc;
  const __m256i *vPrev = (const __m256i *)prev;
  for (int c = 0; c < HIDDEN_CHUNKS; ++c) {
    __m256i v = _mm256_add_epi16(vPrev[c], base);
    for (int k = 0; k < nAdd; ++k) {
      __m256i x = expand_mask(add[k][c], bitTable);
      v = _mm256_sub_epi16(v, _mm256_add_epi16(x, x));
    }
    for (int k = 0; k < nSub; ++k) {
      __m256i x = expand_mask(sub[k][c], bitTable);
      v = _mm256_add_epi16(v, _mm256_add_epi16(x, x));
    }
    vAcc[c] = v;
  }
}

#else  // portable fallback

static inline void apply_columns(int16_t *acc, const int16_t *prev,
                                 const uint16_t **add, int nAdd, const uint16_t **sub, int nSub) {
  for (int i = 0; i < HIDDEN_WIDTH; ++i) {
    int c = i / 16, b = i % 16, v = prev[i];
    for (int k = 0; k < nAdd; ++k) v += 2 * ((add[k][c] >> b) & 1) - 1;
    for (int k = 0; k < nSub; ++k) v -= 2 * ((sub[k][c] >> b) & 1) - 1;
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
  apply_columns(accumulator->colors[pov], Zero, cols, n, NULL, 0);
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
  const int16_t *acc[2] = { accumulator->colors[sideToMove], accumulator->colors[!sideToMove] };
  int64_t total = NNUE.outputBias;
#if defined(__AVX2__)
  const __m128i shift = _mm_cvtsi32_si128(NNUE.ftShift);
  const __m256i zero = _mm256_setzero_si256();
  __m256i sum = _mm256_setzero_si256();
  for (int side = 0; side < 2; ++side) {
    const int32_t *q = &NNUE.outputWeights[side * MOTHER_WIDTH];
    for (int i = 0; i < HIDDEN_CHUNKS; ++i) {             // 16 rows = 8 neurons per step
      __m256i a = _mm256_load_si256((const __m256i *)(acc[side] + 16 * i));
      __m256i m = _mm256_load_si256((const __m256i *)(NNUE.pairMul + 16 * i));
      __m256i pre = _mm256_add_epi32(_mm256_madd_epi16(a, m),            // acc_2i m_2i + acc_2i+1 m_2i+1
                                     _mm256_load_si256((const __m256i *)(NNUE.bias + 8 * i)));
      pre = _mm256_sra_epi32(pre, shift);
      __m256i c = _mm256_min_epi32(_mm256_max_epi32(pre, zero),
                                   _mm256_load_si256((const __m256i *)(NNUE.ceiling + 8 * i)));
      __m256i w = _mm256_loadu_si256((const __m256i *)(q + 8 * i));
      if (NNUE.screlu) c = _mm256_mullo_epi32(c, c);
      sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(c, w));    // |q c^2| <= 127 * 255^2 per term
    }
  }
  int32_t lanes[8];
  memcpy(lanes, &sum, sizeof(lanes));
  for (int k = 0; k < 8; ++k) total += lanes[k];
#else
  for (int side = 0; side < 2; ++side) {
    const int32_t *q = &NNUE.outputWeights[side * MOTHER_WIDTH];
    for (int i = 0; i < MOTHER_WIDTH; ++i) {
      int32_t pre = (acc[side][2 * i] * NNUE.pairMul[2 * i] + acc[side][2 * i + 1] * NNUE.pairMul[2 * i + 1]
                     + NNUE.bias[i]) >> NNUE.ftShift;
      int64_t c = pre < 0 ? 0 : pre > NNUE.ceiling[i] ? NNUE.ceiling[i] : pre;
      total += NNUE.screlu ? q[i] * c * c : q[i] * c;
    }
  }
#endif
  return (Value)((total * NNUE.outputMul) >> NNUE.outputShift);
}
