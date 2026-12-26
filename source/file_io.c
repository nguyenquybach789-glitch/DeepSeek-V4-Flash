#include "file_io.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LINE_MAX_LEN 256

// Mỗi dòng dữ liệu chỉ chứa một từ hex, có thể có khoảng trắng hai bên.
static int read_hex_file(const char *path, bf16 *bf, float *fp32, size_t count)
{
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Khong mo duoc file: %s\n", path);
        return -1;
    }

    const size_t digits = bf ? 4 : 8;
    const char *space = " \t\r\n";
    char line[LINE_MAX_LEN];
    size_t n = 0, line_no = 0;
    while (fgets(line, sizeof line, fp)) {
        line_no++;
        if (!strchr(line, '\n') && !feof(fp)) {
            fprintf(stderr, "%s:%zu: line too long or invalid\n", path, line_no);
            goto error;
        }
        char *start = line + strspn(line, space);
        if (!*start || !strncmp(start, "//", 2)) continue;

        size_t len = strspn(start, "0123456789abcdefABCDEF");
        char *end = start + len;
        if (len != digits || end[strspn(end, space)] != '\0') {
            fprintf(stderr, "%s:%zu: expected %zu hex digits\n", path, line_no, digits);
            goto error;
        }
        if (n == count) {
            fprintf(stderr, "%s:%zu: extra data after %zu values\n", path, line_no, count);
            goto error;
        }

        uint32_t bits = (uint32_t)strtoul(start, NULL, 16);
        if (bf) bf[n].bits = (uint16_t)bits;
        else memcpy(&fp32[n], &bits, sizeof bits);
        n++;
    }
    if (ferror(fp)) {
        fprintf(stderr, "%s: read error\n", path);
        goto error;
    }
    if (n != count) {
        fprintf(stderr, "%s: expected %zu values, got %zu\n", path, count, n);
        goto error;
    }
    return fclose(fp) == 0 ? 0 : -1;

error:
    fclose(fp);
    return -1;
}

int read_bf16_file(const char *path, bf16 *dst, size_t count)
{
    return read_hex_file(path, dst, NULL, count);
}

int read_f32_hex_file(const char *path, float *dst, size_t count)
{
    return read_hex_file(path, NULL, dst, count);
}

int write_bf16_file(const char *path, const char *header, const bf16 *src, size_t count)
{
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "Khong ghi duoc file: %s\n", path);
        return -1;
    }
    int failed = fprintf(fp, "%s\n", header) < 0;
    for (size_t i = 0; i < count && !failed; i++)
        failed = fprintf(fp, "%04x\n", (unsigned)src[i].bits) < 0;
    if (fclose(fp) != 0 || failed) {
        fprintf(stderr, "%s: write error\n", path);
        return -1;
    }
    return 0;
}
