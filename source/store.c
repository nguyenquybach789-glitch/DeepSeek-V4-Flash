#include "store.h"

void store_i_x_A(const registers_format *regs, RAB_format *RAB, int token_id) {
    memcpy(RAB->i_x_A[token_id], regs->y_l, sizeof(regs->y_l));
}
