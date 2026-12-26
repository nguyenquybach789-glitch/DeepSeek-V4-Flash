#include "verify.h"
#include "file_io.h"
#include <math.h>
#include <stdio.h>

#define Y_COUNT ((size_t)N_TOKEN * D_MODEL)

const char *status_name(VerifyStatus status)
{
    switch (status) {
        case VERIFY_EXACT: return "EXACT";
        case VERIFY_PASS:  return "PASS";
        default:           return "FAIL";
    }
}

// Đọc và tính RMS của golden đúng một lần cho mỗi layer.
int load_golden(const char *path, Golden *golden)
{
    if (read_bf16_file(path, golden->values, Y_COUNT) != 0)
        return 1;

    golden->energy = 0;
    size_t finite_count = 0;
    for (size_t i = 0; i < Y_COUNT; i++) {
        double g = bf16_to_fp32(golden->values[i]);
        if (isfinite(g)) {
            golden->energy += g * g;
            finite_count++;
        }
    }
    double rms = finite_count ? sqrt(golden->energy / (double)finite_count) : 0;
    golden->atol = 0.001 * rms;
    return 0;
}

VerifyResult compare_golden(const RAB_format *rab, const Golden *golden)
{
    VerifyResult result = {0};
    double abs_sum = 0, squared_sum = 0;
    size_t pairs = 0;
    for (size_t i = 0; i < Y_COUNT; i++) {
        bf16 actual = rab->i_x_A[i / D_MODEL][i % D_MODEL];
        bf16 ref = golden->values[i];
        double c = bf16_to_fp32(actual);
        double g = bf16_to_fp32(ref);
        if (actual.bits != ref.bits) result.mismatch++;
        if (!isfinite(c) || !isfinite(g)) {
            if (!isfinite(c)) result.nonfinite++;
            if (!isfinite(g)) result.nonfinite++;
            result.outliers++;
            continue;
        }
        pairs++;
        double err = fabs(c - g);
        abs_sum += err;
        squared_sum += err * err;
        if (err > result.max_ae) result.max_ae = err;
        if (err > golden->atol + 0.015625 * fabs(g)) result.outliers++;
    }

    result.mae = pairs ? abs_sum / (double)pairs : NAN;
    if (!pairs) result.max_ae = NAN;
    if (golden->energy > 0)
        result.relative_rmse = sqrt(squared_sum / golden->energy);
    else
        result.relative_rmse = squared_sum > 0 ? INFINITY : 0;

    if (result.nonfinite || result.outliers > Y_COUNT / 100 || result.relative_rmse > 0.01)
        result.status = VERIFY_FAIL;
    else if (result.mismatch)
        result.status = VERIFY_PASS;
    else
        result.status = VERIFY_EXACT;
    return result;
}

void print_errors(const VerifyResult *r)
{
    double exact_pct = floor(1e6 * (double)(Y_COUNT - r->mismatch) / Y_COUNT) / 1e4;
    printf("%s N=%zu MAE=%.8g MaxAE=%.8g n_diff=%zu exact=%.4f%% "
           "out=%zu (%.6f%%) RMSE/RMS=%.8g nonfin=%zu",
           status_name(r->status), Y_COUNT, r->mae, r->max_ae, r->mismatch,
           exact_pct, r->outliers, 100.0 * (double)r->outliers / Y_COUNT,
           r->relative_rmse, r->nonfinite);
    if (r->outliers > Y_COUNT / 100) printf(" [out%%]");
    if (r->relative_rmse > 0.01) printf(" [RMSE/RMS]");
    if (r->nonfinite) printf(" [NaN/Inf]");
    putchar('\n');
}
