#include <stdio.h>
#include <math.h>
#include <string.h>
#include "config.h"
#include "data_structure.h"
#include "data_type.h"
#include "file_io.h"
#include "kernel.h"
#include "store.h"

#define PATH_X    "data/layer 00/in_x.txt"
#define PATH_A    "data/layer 00/attn_hc_pre_pre.txt"
#define PATH_OUT  "data/out_y.txt"

static DDR4_format     DDR4;
static RAB_format      RAB;
static registers_format REG;
static bf16            Y_all[N_TOKEN][D_MODEL];

static int run_layer(const char *path_x, const char *path_a)
{
    /* DDR4: đọc X và A từ file */
    if (read_bf16_file(path_x, &DDR4.i_x[0][0][0], (size_t)N_TOKEN * N_HC * D_MODEL) != 0)
        return 1;
    if (read_f32_hex_file(path_a, &DDR4.A[0][0], (size_t)N_TOKEN * N_HC) != 0)
        return 1;

    /* Với từng token: đưa A, X vào thanh ghi, tính Y = A * X, ghi vào RAB */
    for (int t = 0; t < N_TOKEN; t++) {
        memcpy(REG.A_l, DDR4.A[t], sizeof(REG.A_l));
        memcpy(REG.x_i, DDR4.i_x[t], sizeof(REG.x_i));

        matmul_A_X(&REG);
        store_lc_o_y(&REG, &RAB, 0);

        memcpy(Y_all[t], RAB.o_y[0], sizeof(Y_all[t]));
    }

    return 0;
}


#define LAYERS 5
#define Y_COUNT ((size_t)N_TOKEN * D_MODEL)
static bf16 golden[Y_COUNT];

static int compare_y(const bf16 *actual, const bf16 *ref, size_t n)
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
    printf("bf16/bf16 N=%zu MAE=%.8g MaxAE=%.8g n_diff=%zu exact=%.4f%% "
           "out=%zu (%.6f%%) RMSE/RMS=%.8g nonfin=%zu %s%s%s%s%s\n",
           n, pairs ? sae / pairs : NAN, pairs ? maxae : NAN,
           diff, floor(1e6 * (n - diff) / n) / 1e4, out, 100.0 * out / n,
           relative, nonfin, pass ? "PASS" : "FAIL", out > n / 100 ? " [out%]" : "",
           relative > 0.01 ? " [RMSE/RMS]" : "", nonfin ? " [NaN/Inf]" : "",
           diff ? "" : " BIT-EXACT");
    return pass;
}

static int verify_all(void)
{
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
        if (run_layer(x, a) || read_bf16_file(y, golden, Y_COUNT))
            return 2;
        printf("Layer %02d attn.hc_pre.y  ", l);
        passed += compare_y(&Y_all[0][0], golden, Y_COUNT);
    }
    printf("PASS %d/%d layers\n", passed, LAYERS);
    return passed == LAYERS ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--verify") == 0)
        return verify_all();

    const char *path_a = argc > 2 ? argv[2] : PATH_A;
    const char *path_out = argc > 3 ? argv[3] : PATH_OUT;
    if (run_layer(argc > 1 ? argv[1] : PATH_X, path_a))
        return 1;
    if (write_bf16_file(path_out, "// prefill/out.y shape=(1, 256, 4096) dtype=bfloat16 row-major",
                        &Y_all[0][0], (size_t)N_TOKEN * D_MODEL) != 0)
        return 1;

    printf("Da tinh Y cho %d token, ghi ra %s\n", N_TOKEN, path_out);
    printf("Token 0, 4 gia tri dau (hex bf16): ");
    for (int j = 0; j < 4; j++)
        printf("%04x ", (unsigned)Y_all[0][j].bits);
    printf("\n");
    return 0;
}
