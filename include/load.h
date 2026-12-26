#ifndef LOAD_H
#define LOAD_H

#include "data_structure.h"

void load_local_A(const A_format *input, registers_format *reg, int token);
void load_local_i_x(const RAB_format *rab, registers_format *reg, int token);

#endif
