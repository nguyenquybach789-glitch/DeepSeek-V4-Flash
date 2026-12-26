#ifndef DATA_STRUCTURE_H
#define DATA_STRUCTURE_H

#include <stdint.h>
#include "data_type.h"
#include "config.h"

/* Hệ số FP32 được cấp sẵn từ file cho từng token. */
typedef struct {
    float A_l[N_TOKEN][N_HC];
} A_format;

/* Matmul đọc X từ RAB và ghi Y vào vùng i_x_A cho RMSNorm. */
typedef struct {
    bf16 i_x[N_TOKEN][N_HC][D_MODEL];
    bf16 i_x_A[N_TOKEN][D_MODEL];
} RAB_format;

/* Thanh ghi cục bộ: A, X và Y = A * X của một token */
typedef struct {
    float A_l[N_HC];
    bf16  x_i[N_HC][D_MODEL];
    bf16  y_l[D_MODEL];
} registers_format;

#endif
