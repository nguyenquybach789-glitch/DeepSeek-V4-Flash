#include "tiling.h"
#include <stdlib.h>
#include <string.h>

static size_t min_size(size_t a, size_t b)
{
    return a < b ? a : b;
}

// Một lần Load A giữ đủ hệ số của nhóm token cho mọi tile K và D.
static void load_a(const A_format *input, size_t t0, size_t ts,
                   float a[][N_HC], Unit *st)
{
    size_t bytes = ts * sizeof(a[0]);
    memcpy(a, &input->A_l[t0], bytes);
    st->read_calls++;
    st->bytes_read += bytes;
}

// Một lần Load X gom các đoạn cột của cùng một tile từ RAB.
// cfg xác định kích thước buffer, cur xác định phần hợp lệ ở biên.
static void load_x(const RAB_format *rab, size_t t0, size_t k0, size_t d0,
                   const TileConfig *cfg, TileConfig cur,
                   bf16 x[][cfg->Tk][cfg->Td], Unit *st)
{
    size_t row_bytes = cur.Td * sizeof(bf16);
    for (size_t t = 0; t < cur.Ts; t++)
        for (size_t k = 0; k < cur.Tk; k++)
            memcpy(x[t][k], &rab->i_x[t0 + t][k0 + k][d0], row_bytes);

    st->read_calls++;
    st->bytes_read += cur.Ts * cur.Tk * row_bytes;
}

// Một lần Compute cập nhật Ts x Td tổng FP32 bằng Tk kênh.
static void kernel_matmul_tile(const TileConfig *cfg, TileConfig cur, size_t k0,
                               float a[][N_HC], bf16 x[][cfg->Tk][cfg->Td],
                               float acc[][cfg->Td], Unit *st)
{
    for (size_t t = 0; t < cur.Ts; t++)
        for (size_t k = 0; k < cur.Tk; k++)
            for (size_t d = 0; d < cur.Td; d++)
                acc[t][d] += a[t][k0 + k] * bf16_to_fp32(x[t][k][d]);

    size_t macs = cur.Ts * cur.Tk * cur.Td;
    st->compute_calls++;
    st->fp32_ops += 2 * macs;
    st->cast_ops += macs;  // X từ BF16 sang FP32
}

static void write_y(RAB_format *rab, size_t t0, size_t d0,
                    const TileConfig *cfg, TileConfig cur,
                    float acc[][cfg->Td], bf16 y[][cfg->Td], Unit *st)
{
    for (size_t t = 0; t < cur.Ts; t++) {
        for (size_t d = 0; d < cur.Td; d++)
            y[t][d] = fp32_to_bf16(acc[t][d]);
        memcpy(&rab->i_x_A[t0 + t][d0], y[t], cur.Td * sizeof(bf16));
    }
    st->write_calls++;
    st->bytes_write += cur.Ts * cur.Td * sizeof(bf16);
    st->cast_ops += cur.Ts * cur.Td;  // Y từ FP32 sang BF16
}

int run_matmul_tiled(const A_format *input, RAB_format *rab,
                     const TileConfig *cfg, Unit *stats)
{
    *stats = (Unit){0};
    size_t ts = cfg->Ts, tk = cfg->Tk, td = cfg->Td;
    if (ts == 0 || ts > N_TOKEN || tk == 0 || tk > N_HC || td == 0 || td > D_MODEL)
        return 1;

    // Mỗi con trỏ trỏ đến một hàng của buffer. Cấp phát đủ ts hàng trên heap.
    float (*a)[N_HC] = malloc(ts * sizeof(*a));
    bf16 (*x)[tk][td] = malloc(ts * sizeof(*x));
    float (*acc)[td] = malloc(ts * sizeof(*acc));
    bf16 (*y)[td] = malloc(ts * sizeof(*y));
    int failed = !a || !x || !acc || !y;
    if (failed) goto done;
    stats->sram_bytes = ts * (sizeof(*a) + sizeof(*x) + sizeof(*acc) + sizeof(*y));

    TileConfig cur;
    for (size_t t0 = 0; t0 < N_TOKEN; t0 += ts) {
        cur.Ts = min_size(ts, N_TOKEN - t0);
        load_a(input, t0, cur.Ts, a, stats);

        for (size_t d0 = 0; d0 < D_MODEL; d0 += td) {
            cur.Td = min_size(td, D_MODEL - d0);
            memset(acc, 0, cur.Ts * sizeof(*acc));

            for (size_t k0 = 0; k0 < N_HC; k0 += tk) {
                cur.Tk = min_size(tk, N_HC - k0);
                load_x(rab, t0, k0, d0, cfg, cur, x, stats);
                kernel_matmul_tile(cfg, cur, k0, a, x, acc, stats);
            }

            // Chỉ làm tròn một lần sau khi đã cộng đủ N_HC kênh.
            write_y(rab, t0, d0, cfg, cur, acc, y, stats);
        }
    }

done:
    free(a);
    free(x);
    free(acc);
    free(y);
    return failed;
}
