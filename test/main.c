#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "file_io.h"
#include "kernel.h"
#include "load.h"
#include "store.h"
#include "tiling.h"
#include "verify.h"

#define LAYERS 5
#define CONFIG_COUNT (sizeof(configs) / sizeof(configs[0]))

static const TileConfig configs[] = {
    // Ts   Tk    Td
    {   1,   4, 4096 },
    { 128,   4, 1024 },
    {  64,   2,  512 },
    {  32,   1,  256 },
    {  16,   4,  128 },
    {  16,   2,  256 },
    {   2,   1,  128 },
    {   4,   4,  128 },
    {   4,   2,  128 },
};

#define PATH_X    "data/layer 00/in_x.txt"
#define PATH_A    "data/layer 00/attn_hc_pre_pre.txt"
#define PATH_OUT  "data/out_y.txt"

static A_format        A;
static RAB_format      RAB;
static registers_format REG;

static int load_layer(const char *path_x, const char *path_a)
{
    /* Nạp X vào RAB và đọc hệ số A_l từ file */
    if (read_bf16_file(path_x, &RAB.i_x[0][0][0], (size_t)N_TOKEN * N_HC * D_MODEL) != 0)
        return 1;
    if (read_f32_hex_file(path_a, &A.A_l[0][0], (size_t)N_TOKEN * N_HC) != 0)
        return 1;

    return 0;
}

static void run_layer(void)
{
    /* Với từng token: đưa A, X vào thanh ghi, tính Y = A * X, ghi vào RAB */
    for (int t = 0; t < N_TOKEN; t++) {
        load_local_A(&A, &REG, t);
        load_local_i_x(&RAB, &REG, t);
        matmul_A_X(&REG);
        store_i_x_A(&REG, &RAB, t);
    }
}

static Golden golden;

static int load_test_case(int layer)
{
    char x[128], a[128], y[128];
    if (layer == 0)
        strcpy(x, PATH_X);
    else
        snprintf(x, sizeof x, "data/layer %02d/out.txt", layer - 1);
    const char *coeff = layer == 0 ? "attn_hc_pre_pre.txt" : "attn.hc_pre.pre.txt";
    snprintf(a, sizeof a, "data/layer %02d/%s", layer, coeff);
    snprintf(y, sizeof y, "data/layer %02d/attn.hc_pre.y.txt", layer);
    return load_layer(x, a) || load_golden(y, &golden);
}

typedef struct {
    Unit stats;
    VerifyStatus status;
} Report;

static void print_summary(const TileConfig *list, const Report *rows, size_t count)
{
    const double mib = 1024.0 * 1024.0;
    puts("\nMATMUL | Per layer | Read = A + X | Write = Y | Verify: all layers");
    puts("Ts x Tk x Td | SRAM KiB | FP32 Ops | Compute | ReadCall | WrCall | Rd MiB | Wr MiB | Tot MiB | Verify");
    puts("-------------+----------+----------+---------+----------+--------+--------+--------+---------+--------");
    for (size_t i = 0; i < count; i++) {
        const Unit *s = &rows[i].stats;
        char label[32];
        snprintf(label, sizeof label, "%zux%zux%zu", list[i].Ts, list[i].Tk, list[i].Td);
        printf("%-12s | %8.2f | %8zu | %7zu | %8zu | %6zu | %6.4f | %6.4f | %7.4f | %s\n",
               label, (double)s->sram_bytes / 1024, s->fp32_ops, s->compute_calls,
               s->read_calls, s->write_calls, (double)s->bytes_read / mib,
               (double)s->bytes_write / mib, (double)(s->bytes_read + s->bytes_write) / mib,
               status_name(rows[i].status));
    }
    puts("EXACT = PASS BIT-EXACT on every layer");
}

// list == NULL chạy kernel gốc. Các cấu hình dùng chung dữ liệu của từng layer.
static int verify_all(const TileConfig *list, size_t count)
{
    Report rows[CONFIG_COUNT] = {0};
    size_t passed = 0;
    for (int layer = 0; layer < LAYERS; layer++) {
        if (load_test_case(layer)) return 2;

        for (size_t i = 0; i < count; i++) {
            // BF16 0xFFFF là NaN. Phần tử chưa ghi sẽ làm kiểm thử thất bại.
            memset(RAB.i_x_A, 0xFF, sizeof RAB.i_x_A);
            if (list) {
                if (run_matmul_tiled(&A, &RAB, &list[i], &rows[i].stats)) {
                    fprintf(stderr, "Cannot run tile %zux%zux%zu\n",
                            list[i].Ts, list[i].Tk, list[i].Td);
                    return 2;
                }
            } else {
                run_layer();
            }

            VerifyResult result = compare_golden(&RAB, &golden);
            // Giữ trạng thái xấu nhất trong 5 layer: FAIL < PASS < EXACT.
            if (layer == 0 || result.status < rows[i].status)
                rows[i].status = result.status;
            if (result.status != VERIFY_FAIL) passed++;
            if (!list || result.status != VERIFY_EXACT) {
                if (list) printf("[%zux%zux%zu] ", list[i].Ts, list[i].Tk, list[i].Td);
                printf("Layer %02d attn.hc_pre.y  ", layer);
                if (result.status == VERIFY_EXACT) puts("PASS BIT-EXACT");
                else print_errors(&result);
            }
        }
    }
    if (list) print_summary(list, rows, count);
    printf("PASS %zu/%zu %s\n", passed, LAYERS * count, count == 1 ? "layers" : "checks");
    return passed == LAYERS * count ? 0 : 1;
}

static size_t parse_size(const char *text, long limit)
{
    char *end;
    long value = strtol(text, &end, 10);
    if (*end || value < 1 || value > limit) return 0;
    return (size_t)value;
}

static int run_custom_tile(int argc, char **argv)
{
    if (argc == 5) {
        TileConfig tile = {
            parse_size(argv[2], N_TOKEN),
            parse_size(argv[3], N_HC),
            parse_size(argv[4], D_MODEL)
        };
        if (tile.Ts && tile.Tk && tile.Td) return verify_all(&tile, 1);
    }
    fprintf(stderr, "Usage: --tile Ts Tk Td (max %d %d %d)\n", N_TOKEN, N_HC, D_MODEL);
    return 2;
}

static int run_from_files(int argc, char **argv)
{
    const char *path_a = argc > 2 ? argv[2] : PATH_A;
    const char *path_out = argc > 3 ? argv[3] : PATH_OUT;
    if (load_layer(argc > 1 ? argv[1] : PATH_X, path_a))
        return 1;
    run_layer();
    if (write_bf16_file(path_out, "// prefill/out.y shape=(1, 256, 4096) dtype=bfloat16 row-major",
                        &RAB.i_x_A[0][0], (size_t)N_TOKEN * D_MODEL) != 0)
        return 1;

    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--verify")) return verify_all(NULL, 1);
    if (argc == 2 && !strcmp(argv[1], "--tiles")) return verify_all(configs, CONFIG_COUNT);
    if (argc > 1 && !strcmp(argv[1], "--tile")) return run_custom_tile(argc, argv);
    if (argc > 4 || (argc > 1 && !strncmp(argv[1], "--", 2))) {
        fprintf(stderr, "Usage: %s [X [A [Y]]] | --verify | --tiles | --tile Ts Tk Td\n", argv[0]);
        return 2;
    }
    return run_from_files(argc, argv);
}
