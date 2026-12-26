#ifndef TILING_H
#define TILING_H

#include <stddef.h>
#include "data_structure.h"

typedef struct {
    size_t Ts;  // Số token
    size_t Tk;  // Số kênh tích lũy
    size_t Td;  // Số cột đầu ra
} TileConfig;

typedef struct {
    size_t fp32_ops;
    size_t cast_ops;
    size_t compute_calls;
    size_t read_calls;   // Đọc A và X
    size_t write_calls;  // Ghi Y về RAB
    size_t bytes_read;
    size_t bytes_write;
    size_t sram_bytes;   // A, X, tổng FP32 và Y
} Unit;

int run_matmul_tiled(const A_format *input, RAB_format *rab,
                     const TileConfig *cfg, Unit *stats);

#endif
