#ifndef TILING_H
#define TILING_H

#include <stddef.h>
#include "data_structure.h"

typedef struct {
    const char *name;
    int Ts;  // Số token mỗi nhóm
    int Tk;  // Số kênh nhân cộng mỗi lượt
    int Td;  // Số cột đầu ra mỗi tile
} TileConfig;

typedef struct {
    size_t fp32_ops;       // Một nhân và một cộng trên mỗi MAC
    size_t cast_ops;       // X sang FP32 và Y sang BF16
    size_t compute_calls;
    size_t read_calls;     // Tổng số lần đọc A và X
    size_t write_calls;
    size_t bytes_read;     // Tổng A và X
    size_t bytes_write;    // Ghi i_x_A vào RAB
    size_t sram_bytes;     // A, X, tổng FP32 và Y
    size_t a_calls;
    size_t a_bytes;        // Hệ số FP32 từ file
    size_t rab_read;       // X từ RAB
} Unit;

int run_matmul_tiled(const A_format *input, RAB_format *rab,
                     const TileConfig *cfg, Unit *stats);

#endif
