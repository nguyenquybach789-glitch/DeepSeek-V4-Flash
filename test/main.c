#include <stdio.h>
#include <math.h>
#include <string.h>
#include "config.h"
#include "data_structure.h"
#include "data_type.h"
#include "file_io.h"
#include "kernel.h"
#include "load.h"
#include "store.h"
#include "tiling.h"

#include <stdlib.h>

// Mỗi dòng gồm tên cấu hình, Ts, Tk, Td.
static const TileConfig configs[] = {
    {"Ts1_Tk4_Td4096", 1, 4, 4096},
    {"Ts128_Tk4_Td1024",  128, 4, 1024},
    {"Ts64_Tk2_Td512",  64, 2, 512},
    {"Ts32_Tk1_Td256",  32, 1, 256},
    {"Ts16_Tk4_Td128",  16, 4, 128},
    {"Ts16_Tk2_Td256",  16, 2, 256},
    {"Ts2_Tk1_Td128",  2, 1, 128},
    {"Ts4_Tk4_Td128",  4, 4, 128},
    {"Ts4_Tk2_Td128",  4, 2, 128},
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

#define LAYERS 5
#define Y_COUNT ((size_t)N_TOKEN * D_MODEL)
static bf16 golden[Y_COUNT];

static int compare_y(const bf16 *actual, const bf16 *ref, size_t n,
                     const char *name, int layer, const char **result)
{
    double energy = 0, sae = 0, sse = 0, maxae = 0;
    size_t diff = 0, nonfin = 0, pairs = 0, out = 0, ng = 0;
    for (size_t i = 0; i < n; ++i) {
        double g = bf16_to_fp32(ref[i]);
        if (isfinite(g)) {
            energy += g * g;
            ++ng;
        }
    }
    double atol = ng ? 0.001 * sqrt(energy / ng) : 0;
    for (size_t i = 0; i < n; ++i) {
        double g = bf16_to_fp32(ref[i]), c = bf16_to_fp32(actual[i]);
        diff += actual[i].bits != ref[i].bits;
        if (!isfinite(g) || !isfinite(c)) {
            nonfin += !isfinite(g) + !isfinite(c);
            ++out;
            continue;
        }
        ++pairs;
        double err = fabs(c - g);
        sae += err;
        sse += err * err;
        if (err > maxae) maxae = err;
        if (err > atol + 0.015625 * fabs(g)) ++out;
    }
    double relative = energy ? sqrt(sse / energy) : (sse ? INFINITY : 0);
    int pass = out <= n / 100 && relative <= 0.01 && !nonfin;
    *result = !pass ? "FAIL" : diff ? "PASS" : "EXACT";
    if (pass && !diff) return 1;

    printf("[%s] Layer %02d attn.hc_pre.y  ", name, layer);
    printf("bf16/bf16 N=%zu MAE=%.8g MaxAE=%.8g n_diff=%zu exact=%.4f%% "
           "out=%zu (%.6f%%) RMSE/RMS=%.8g nonfin=%zu %s%s%s%s%s\n",
           n, pairs ? sae / pairs : NAN, pairs ? maxae : NAN,
           diff, floor(1e6 * (n - diff) / n) / 1e4, out, 100.0 * out / n,
           relative, nonfin, pass ? "PASS" : "FAIL", out > n / 100 ? " [out%]" : "",
           relative > 0.01 ? " [RMSE/RMS]" : "", nonfin ? " [NaN/Inf]" : "",
           diff ? "" : " BIT-EXACT");
    return pass;
}

typedef struct {
    Unit stats;
    const char *result[LAYERS];
} Report;

static void print_summary(const TileConfig *list, const Report *rows, int count)
{
    const double mib = 1024.0 * 1024.0;
    puts("\nMATMUL | Per layer | Read = A + X | Write = Y | Verify: all layers");
    puts("Ts x Tk x Td | SRAM KiB | FP32 Ops | Compute | ReadCall | WrCall | Rd MiB | Wr MiB | Tot MiB | Verify");
    puts("-------------+----------+----------+---------+----------+--------+--------+--------+---------+--------");
    for (int i = 0; i < count; i++) {
        const Unit *s = &rows[i].stats;
        int passed = 0, exact = 0;
        for (int l = 0; l < LAYERS; l++) {
            passed += strcmp(rows[i].result[l], "FAIL") != 0;
            exact += strcmp(rows[i].result[l], "EXACT") == 0;
        }
        const char *status = passed < LAYERS ? "FAIL" : exact == LAYERS ? "EXACT" : "PASS";
        char label[32];
        snprintf(label, sizeof label, "%dx%dx%d", list[i].Ts, list[i].Tk, list[i].Td);
        printf("%-12s | %8.2f | %8zu | %7zu | %8zu | %6zu | %6.4f | %6.4f | %7.4f | %s\n",
               label, s->sram_bytes / 1024.0, s->fp32_ops, s->compute_calls,
               s->read_calls, s->write_calls, s->bytes_read / mib, s->bytes_write / mib,
               (s->bytes_read + s->bytes_write) / mib, status);
    }
    puts("EXACT = PASS BIT-EXACT on every layer");
}

static void format_range(char *cell, size_t low, size_t high)
{
    if (low == high)
        snprintf(cell, 32, "%zu", low);
    else
        snprintf(cell, 32, "%zu..%zu", low, high);
}

static void print_tables(const TileConfig *list, const Report *rows, int count)
{
    if (list) {
        const char *headers[] = {
            "Ts", "Tk", "Td", "SRAM", "LdA", "LdX", "Read", "Compute", "WrY",
            "A(B)", "X(B)", "Y(B)", "MAC/call", "MAC", "FP32", "Cast",
            "A MB", "RAB in", "RAB out", "Total MB"
        };
        enum { COLS = sizeof headers / sizeof headers[0] };
        int width[COLS];
        for (int j = 0; j < COLS; j++)
            width[j] = (int)strlen(headers[j]);

        puts("\nTILING | A=reuse | Per layer | MAC = MUL = ADD");
        puts("SRAM (B) | Calls: LdA + LdX = Read, Compute, WrY");
        puts("Per call: A, X, Y in bytes, MAC/call (min..max for edge tiles)");
        puts("Traffic (MB): A input, RAB in = read X, RAB out = write Y, Total");

        // Đo độ rộng từng cột trước khi in để cả tile biên cũng thẳng hàng.
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1) {
                for (int j = 0; j < COLS; j++)
                    printf("%s%*s", j ? "|" : "", width[j], headers[j]);
                putchar('\n');
                for (int j = 0; j < COLS; j++) {
                    if (j) putchar('+');
                    for (int k = 0; k < width[j]; k++) putchar('-');
                }
                putchar('\n');
            }
            for (int i = 0; i < count; i++) {
                const Unit *s = &rows[i].stats;
                int ts = list[i].Ts, tk = list[i].Tk, td = list[i].Td;
                int last_ts = (N_TOKEN - 1) % ts + 1;
                int last_tk = (N_HC - 1) % tk + 1;
                int last_td = (D_MODEL - 1) % td + 1;
                int full = tk == N_HC && td == D_MODEL;
                char cell[COLS][32];
                size_t calls[] = {ts, tk, td, s->sram_bytes, s->a_calls,
                    s->read_calls - s->a_calls, s->read_calls, s->compute_calls, s->write_calls};
                for (int j = 0; j < 9; j++)
                    snprintf(cell[j], 32, "%zu", calls[j]);
                format_range(cell[9], last_ts * sizeof(A.A_l[0]), ts * sizeof(A.A_l[0]));
                format_range(cell[10], last_ts * sizeof(RAB.i_x[0]), ts * sizeof(RAB.i_x[0]));
                format_range(cell[11], last_ts * sizeof(RAB.i_x_A[0]), ts * sizeof(RAB.i_x_A[0]));
                format_range(cell[12], (full ? last_ts : 1) * last_tk * last_td,
                             (full ? ts : 1) * tk * td);
                snprintf(cell[13], 32, "%zu", s->fp32_ops / 2);
                snprintf(cell[14], 32, "%zu", s->fp32_ops);
                snprintf(cell[15], 32, "%zu", s->cast_ops);
                snprintf(cell[16], 32, "%.6f", s->a_bytes / 1e6);
                snprintf(cell[17], 32, "%.6f", s->rab_read / 1e6);
                snprintf(cell[18], 32, "%.6f", s->bytes_write / 1e6);
                snprintf(cell[19], 32, "%.6f", (s->bytes_read + s->bytes_write) / 1e6);

                for (int j = 0; j < COLS; j++) {
                    int len = (int)strlen(cell[j]);
                    if (len > width[j]) width[j] = len;
                    if (pass == 1) printf("%s%*s", j ? "|" : "", width[j], cell[j]);
                }
                if (pass == 1) putchar('\n');
            }
        }
    }

    puts("\nGOLDEN | EXACT = PASS BIT-EXACT");
    printf("%-16s", "Config");
    for (int l = 0; l < LAYERS; l++) printf(" | Layer %02d", l);
    putchar('\n');
    for (int i = 0; i < count; i++) {
        printf("%-16s", list ? list[i].name : "Matmul");
        for (int l = 0; l < LAYERS; l++) printf(" | %8s", rows[i].result[l]);
        putchar('\n');
    }
}

static int verify_all(const TileConfig *list, int count, int detail)
{
    Report rows[sizeof(configs) / sizeof(configs[0])] = {0};
    int passed = 0;
    for (int l = 0; l < LAYERS; ++l) {
        char x[128], a[128], y[128];
        // X needs all four channels from the previous full layer.
        if (l == 0)
            strcpy(x, PATH_X);
        else
            snprintf(x, sizeof x, "data/layer %02d/out.txt", l - 1);
        snprintf(a, sizeof a, "data/layer %02d/%s", l,
                 l ? "attn.hc_pre.pre.txt" : "attn_hc_pre_pre.txt");
        snprintf(y, sizeof y, "data/layer %02d/attn.hc_pre.y.txt", l);
        if (load_layer(x, a) || read_bf16_file(y, golden, Y_COUNT))
            return 2;
        for (int i = 0; i < count; ++i) {
            if (list) {
                Unit st;
                if (run_matmul_tiled(&A, &RAB, &list[i], &st)) {
                    fprintf(stderr, "Cannot run %s\n", list[i].name);
                    return 2;
                }
                if (l == 0) rows[i].stats = st;
            } else {
                run_layer();
            }
            passed += compare_y(&RAB.i_x_A[0][0], golden, Y_COUNT,
                                list ? list[i].name : "Matmul", l, &rows[i].result[l]);
        }
    }
    if (list && !detail)
        print_summary(list, rows, count);
    else
        print_tables(list, rows, count);
    printf("PASS %d/%d %s\n", passed, LAYERS*count, count == 1 ? "layers" : "checks");
    return passed == LAYERS*count ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc == 2 && (!strcmp(argv[1], "--tiles") || !strcmp(argv[1], "--tiles-detail")))
        return verify_all(configs, sizeof(configs) / sizeof(configs[0]), !strcmp(argv[1], "--tiles-detail"));

    if (argc > 1 && !strcmp(argv[1], "--tile")) {
        const int limits[] = {N_TOKEN, N_HC, D_MODEL};
        int dims[3] = {0};
        int valid_args = argc == 5 || (argc == 6 && !strcmp(argv[5], "reuse"));
        for (int i = 0; valid_args && i < 3; ++i) {
            char *end;
            long v = strtol(argv[2+i], &end, 10);
            if (*end || v < 1 || v > limits[i]) break;
            dims[i] = (int)v;
        }
        if (!dims[2]) {
            fprintf(stderr, "Usage: --tile Ts Tk Td [reuse] (max %d %d %d)\n",
                    N_TOKEN, N_HC, D_MODEL);
            return 2;
        }
        const TileConfig tile = {"custom", dims[0], dims[1], dims[2]};
        return verify_all(&tile, 1, 0);
    }
    if (argc == 2 && strcmp(argv[1], "--verify") == 0)
        return verify_all(NULL, 1, 0);

    const char *path_a = argc > 2 ? argv[2] : PATH_A;
    const char *path_out = argc > 3 ? argv[3] : PATH_OUT;
    if (load_layer(argc > 1 ? argv[1] : PATH_X, path_a))
        return 1;
    run_layer();
    if (write_bf16_file(path_out, "// prefill/out.y shape=(1, 256, 4096) dtype=bfloat16 row-major",
                        &RAB.i_x_A[0][0], (size_t)N_TOKEN * D_MODEL) != 0)
        return 1;

    printf("Da tinh Y cho %d token, ghi ra %s\n", N_TOKEN, path_out);
    printf("Token 0, 4 gia tri dau (hex bf16): ");
    for (int j = 0; j < 4; j++)
        printf("%04x ", (unsigned)RAB.i_x_A[0][j].bits);
    printf("\n");
    return 0;
}
