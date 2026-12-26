#include "tiling.h"
#include <stdlib.h>
#include <string.h>

static void dma_read_fp32(float *dst, const float *src, size_t count, Unit *st)
{
    memcpy(dst, src, count * sizeof(float));
    st->read_calls += 1;
    st->bytes_read += count * sizeof(float);
    st->a_calls += 1;
    st->a_bytes += count * sizeof(float);
}

static void dma_read_bf16(bf16 *dst, const bf16 *src, size_t count, Unit *st)
{
    memcpy(dst, src, count * sizeof(bf16));
    st->read_calls += 1;
    st->bytes_read += count * sizeof(bf16);
    st->rab_read += count * sizeof(bf16);
}

static void dma_write_bf16(bf16 *dst, const bf16 *src, size_t count, Unit *st)
{
    memcpy(dst, src, count * sizeof(bf16));
    st->write_calls += 1;
    st->bytes_write += count * sizeof(bf16);
}

// Khi Tk = N_HC và Td = D_MODEL, tính cả nhóm token trong một lần gọi.
static void kernel_matmul_block(
    const bf16 *line_buf,
    const float *a_buf,
    bf16 *out_buf,
    int cur_ts,
    Unit *st
)
{
    st->compute_calls += 1;
    for (int i = 0; i < cur_ts; i++) {
        const float *a = a_buf + i * N_HC;
        const bf16 *x = line_buf + (size_t)i * N_HC * D_MODEL;
        bf16 *y = out_buf + (size_t)i * D_MODEL;

        for (int d = 0; d < D_MODEL; d++) {
            float sum = 0.0f;
            for (int k = 0; k < N_HC; k++)
                sum += a[k] * bf16_to_fp32(x[k * D_MODEL + d]);
            y[d] = fp32_to_bf16(sum);
        }
        st->fp32_ops += 2 * N_HC * D_MODEL;
        st->cast_ops += (N_HC + 1) * D_MODEL;
    }
}

// Tích lũy Tk kênh trên Td cột của một token. Các hàng X cách nhau D_MODEL.
static void kernel_accum_tile(
    const bf16 *x_tile,
    const float *a_tile,
    float *sum,
    int cur_tk,
    int cur_td,
    Unit *st
)
{
    st->compute_calls += 1;
    for (int k = 0; k < cur_tk; k++) {
        const bf16 *x_row = x_tile + k * D_MODEL;
        for (int d = 0; d < cur_td; d++)
            sum[d] += a_tile[k] * bf16_to_fp32(x_row[d]);
    }
    st->fp32_ops += 2 * cur_tk * cur_td;
    st->cast_ops += cur_tk * cur_td;
}

int run_matmul_tiled(
    const A_format *input,
    RAB_format *rab,
    const TileConfig *cfg,
    Unit *stats
)
{
    memset(stats, 0, sizeof(*stats));
    int ts = cfg->Ts, tk = cfg->Tk, td = cfg->Td;
    if (ts < 1 || ts > N_TOKEN || tk < 1 || tk > N_HC || td < 1 || td > D_MODEL)
        return 1;

    int full_block = (tk == N_HC && td == D_MODEL);
    size_t blk_elems = (size_t)ts * D_MODEL;
    bf16 *line_buf = malloc(blk_elems * N_HC * sizeof(bf16));
    bf16 *out_buf = malloc(blk_elems * sizeof(bf16));
    float *a_buf = malloc((size_t)ts * N_HC * sizeof(float));
    float *sum = full_block ? NULL : malloc(td * sizeof(float));
    int failed = !line_buf || !out_buf || !a_buf || (!full_block && !sum);
    if (failed) goto done;

    stats->sram_bytes = blk_elems * (N_HC + 1) * sizeof(bf16)
                      + (ts * N_HC + (full_block ? 0 : td)) * sizeof(float);

    for (int t0 = 0; t0 < N_TOKEN; t0 += ts) {
        int cur_ts = (t0 + ts <= N_TOKEN) ? ts : N_TOKEN - t0;

        // Mỗi token có hệ số riêng. Đọc A và X một lần cho cả nhóm Ts.
        dma_read_fp32(a_buf, input->A_l[t0], cur_ts * N_HC, stats);
        dma_read_bf16(line_buf, rab->i_x[t0][0], (size_t)cur_ts * N_HC * D_MODEL, stats);

        if (full_block) {
            kernel_matmul_block(line_buf, a_buf, out_buf, cur_ts, stats);
        } else {
            for (int i = 0; i < cur_ts; i++) {
                const float *a = a_buf + i * N_HC;
                const bf16 *x = line_buf + (size_t)i * N_HC * D_MODEL;
                bf16 *y = out_buf + (size_t)i * D_MODEL;

                for (int d0 = 0; d0 < D_MODEL; d0 += td) {
                    int cur_td = (d0 + td <= D_MODEL) ? td : D_MODEL - d0;
                    memset(sum, 0, cur_td * sizeof(float));

                    for (int k0 = 0; k0 < N_HC; k0 += tk) {
                        int cur_tk = (k0 + tk <= N_HC) ? tk : N_HC - k0;
                        const bf16 *x_tile = x + k0 * D_MODEL + d0;
                        kernel_accum_tile(x_tile, a + k0, sum, cur_tk, cur_td, stats);
                    }

                    // Chỉ làm tròn khi đã cộng đủ các kênh.
                    for (int d = 0; d < cur_td; d++)
                        y[d0 + d] = fp32_to_bf16(sum[d]);
                    stats->cast_ops += cur_td;
                }
            }
        }

        dma_write_bf16(rab->i_x_A[t0], out_buf, (size_t)cur_ts * D_MODEL, stats);
    }

done:
    free(line_buf);
    free(out_buf);
    free(a_buf);
    free(sum);
    return failed;
}
