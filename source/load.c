#include <string.h>
#include "load.h"

void load_local_A(const A_format *input, registers_format *reg, int token)
{
    memcpy(reg->A_l, input->A_l[token], sizeof reg->A_l);
}

void load_local_i_x(const RAB_format *rab, registers_format *reg, int token)
{
    memcpy(reg->x_i, rab->i_x[token], sizeof reg->x_i);
}
