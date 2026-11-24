#pragma once

#include "simd.h"
#include "types.h"

// Bot D (wide_binary/): binary feature transformer from ternary weight splitting.
// HIDDEN_WIDTH = W binary rows = 2 x the mother's width; rows 2i and 2i+1 are the two
// halves of neuron i and are combined before the activation:
//   pre_i = (acc[2i] * m[2i] + acc[2i+1] * m[2i+1] + B_i) >> F,  c_i = clamp(pre_i, 0, T_i)
//   eval  = ((sum q_i c_i^2 + bias) * mul) >> shift
// Network file: wide_binary/train/botd_export.py ("WTB1").
#ifndef EvalFile
#define EvalFile "net.wtn"
#endif

#ifndef HIDDEN_WIDTH
#define HIDDEN_WIDTH    288
#endif

#if HIDDEN_WIDTH % 16 != 0
#error "HIDDEN_WIDTH must be a multiple of 16"
#endif
#define HIDDEN_CHUNKS   (HIDDEN_WIDTH / 16)
#define MOTHER_WIDTH    (HIDDEN_WIDTH / 2)

// One W-bit sign mask per input column (bit set = +1, clear = -1), 16 rows per uint16_t.
struct NNUE {
  _Alignas(32) uint16_t columns[2][6][64][HIDDEN_CHUNKS];   // [ours/theirs][pt][sq]
  _Alignas(32) int16_t pairMul[HIDDEN_WIDTH];               // m, pairs (2i, 2i+1)
  _Alignas(32) int32_t bias[MOTHER_WIDTH];                  // B_i
  _Alignas(32) int32_t ceiling[MOTHER_WIDTH];               // T_i
  _Alignas(32) int32_t outputWeights[2 * MOTHER_WIDTH];     // int8 values, stm half then nstm
  int32_t outputBias;
  int32_t outputMul;     // eval = ((sum + outputBias) * outputMul) >> outputShift
  int32_t outputShift;
  int32_t ftShift;       // F
  int32_t screlu;        // 1 = SCReLU, 0 = CReLU
};
extern struct NNUE NNUE;

struct SquarePiece {
  Square sq;
  Piece pc;
};
typedef struct SquarePiece SquarePiece;

struct DirtyPieces {
  SquarePiece sub0, add0, sub1, add1;

  enum {
    DP_NORMAL, DP_CAPTURE, DP_CASTLING
  } type;
};
typedef struct DirtyPieces DirtyPieces;

struct NNUEAccumulator {
  union {
    _Alignas(SIMD_ALIGNMENT) int16_t colors[COLOR_NB][HIDDEN_WIDTH];
    _Alignas(SIMD_ALIGNMENT) int16_t both[COLOR_NB * HIDDEN_WIDTH];
  };

  bool computed[COLOR_NB];
};
typedef struct NNUEAccumulator NNUEAccumulator;

void nnue_init(void);

void nnue_accumulator_refresh(NNUEAccumulator *accumulator, const Position *pos, Color pov);

void nnue_accumulator_update(
  NNUEAccumulator *accumulator, Square whiteKingSq, Square blackKingSq, Color side, DirtyPieces* dp,
  NNUEAccumulator *prevAccumulator);

Value nnue_evaluate(NNUEAccumulator *accumulator, Color sideToMove);
