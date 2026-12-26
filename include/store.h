#ifndef STORE_H
#define STORE_H

#include "data_structure.h"

/* Thanh ghi -> RAB: ghi y_l vào RAB->i_x_A[token_id] */
void store_i_x_A(
    const registers_format *regs,
    RAB_format *RAB,
    int token_id);

#endif
