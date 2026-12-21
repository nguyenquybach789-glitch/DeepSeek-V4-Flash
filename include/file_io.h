#ifndef FILE_IO_H
#define FILE_IO_H

#include <stddef.h>
#include "data_type.h"

/* Đọc `count` giá trị bf16 dạng hex (mỗi dòng 4 chữ số) từ file.
 * Bỏ qua dòng bắt đầu bằng '//'. Trả về 0 nếu thành công. */
int read_bf16_file(const char *path, bf16 *dst, size_t count);

/* Đọc `count` giá trị float32 dạng hex (mỗi dòng 8 chữ số) từ file.
 * Trả về 0 nếu thành công. */
int read_f32_hex_file(const char *path, float *dst, size_t count);

/* Ghi `count` giá trị bf16 ra file dạng hex, có dòng tiêu đề '//'. */
int write_bf16_file(const char *path, const char *header,
                    const bf16 *src, size_t count);

#endif
