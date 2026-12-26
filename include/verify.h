#ifndef VERIFY_H
#define VERIFY_H

#include <stddef.h>
#include "data_structure.h"

typedef enum {
    VERIFY_FAIL, VERIFY_PASS, VERIFY_EXACT
} VerifyStatus;

typedef struct {
    bf16 values[N_TOKEN * D_MODEL];
    double energy;
    double atol;
} Golden;

typedef struct {
    VerifyStatus status;
    size_t mismatch, outliers, nonfinite;
    double mae, max_ae, relative_rmse;
} VerifyResult;

int load_golden(const char *path, Golden *golden);
VerifyResult compare_golden(const RAB_format *rab, const Golden *golden);
const char *status_name(VerifyStatus status);
void print_errors(const VerifyResult *result);

#endif
