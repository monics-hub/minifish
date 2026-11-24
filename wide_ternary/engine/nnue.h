#pragma once

#include "simd.h"
#include "types.h"

// Bot A: (768 -> HL)x2 -> 1 with a TERNARY feature transformer (wide_ternary/).
// The network file comes from wide_ternary/train/export.py (format "WTN1").
// Build: make ... EXTRACFLAGS='-DHIDDEN_WIDTH=256 -DEvalFile=\"net.wtn\"'
#ifndef EvalFile
#define EvalFile "net.wtn"
#endif

#ifndef HIDDEN_WIDTH
#define HIDDEN_WIDTH    256
#endif

#if HIDDEN_WIDTH % 16 != 0
#error "HIDDEN_WIDTH must be a multiple of 16"
#endif
#define HIDDEN_CHUNKS   (HIDDEN_WIDTH / 16)

// Feature transformer weights are kept as bitmaps, never expanded to int16:
// for every input column (perspective, piece type, square) one HL-bit mask of
// the +1 weights and one of the -1 weights, 16 neurons per uint16_t
// (bit j of chunk c = neuron 16c + j).
// The activation is clamp(acc, 0, ceiling[i]) (per-neuron T_i), then squared
// (SCReLU) or not (CReLU); gamma_i is folded into outputWeights.
struct NNUE {
  _Alignas(32) uint16_t columns[2][6][64][2][HIDDEN_CHUNKS];     // [ours/theirs][pt][sq][+1/-1]
  _Alignas(SIMD_ALIGNMENT) int16_t ceiling[HIDDEN_WIDTH];         // T_i
  _Alignas(SIMD_ALIGNMENT) int16_t featureTransformerBiases[HIDDEN_WIDTH];   // beta_i
  _Alignas(SIMD_ALIGNMENT) int16_t outputWeights[2 * HIDDEN_WIDTH];  // int8 values, stm half then nstm
  int32_t outputBias;
  int32_t outputMul;     // eval = ((sum + outputBias) * outputMul) >> outputShift
  int32_t outputShift;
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
