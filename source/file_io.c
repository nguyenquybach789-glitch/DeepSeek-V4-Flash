#include <stdio.h>
#include <string.h>
#include "file_io.h"

#define LINE_MAX_LEN 256

/* Lấy dòng có giá trị tiếp theo, bỏ qua dòng tiêu đề và dòng trống. */
static int next_value_line(FILE *fp, char *line, size_t n) {
    while (fgets(line, (int)n, fp)) {
        if (line[0] == '/' || line[0] == '\n' || line[0] == '\r' || line[0] == '\0')
            continue;
        return 1;
    }
    return 0;
}

int read_bf16_file(const char *path, bf16 *dst, size_t count) {
    char line[LINE_MAX_LEN];
    size_t k = 0;

    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Khong mo duoc file: %s\n", path);
        return -1;
    }
    while (k < count && next_value_line(fp, line, sizeof line)) {
        unsigned v;
        if (sscanf(line, "%x", &v) != 1 || v > 0xFFFFu) {
            fprintf(stderr, "%s: gia tri khong hop le o vi tri %zu\n", path, k);
            fclose(fp);
            return -1;
        }
        dst[k++].bits = (uint16_t)v;
    }
    int extra = next_value_line(fp, line, sizeof line);
    fclose(fp);

    if (k != count || extra) {
        fprintf(stderr, "%s: can dung %zu gia tri, file co %s\n",
                path, count, extra ? "nhieu hon" : "it hon");
        return -1;
    }
    return 0;
}

int read_f32_hex_file(const char *path, float *dst, size_t count) {
    char line[LINE_MAX_LEN];
    size_t k = 0;

    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Khong mo duoc file: %s\n", path);
        return -1;
    }
    while (k < count && next_value_line(fp, line, sizeof line)) {
        unsigned bits;
        if (sscanf(line, "%x", &bits) != 1) {
            fprintf(stderr, "%s: gia tri khong hop le o vi tri %zu\n", path, k);
            fclose(fp);
            return -1;
        }
        memcpy(&dst[k++], &bits, sizeof(float));
    }
    int extra = next_value_line(fp, line, sizeof line);
    fclose(fp);

    if (k != count || extra) {
        fprintf(stderr, "%s: can dung %zu gia tri, file co %s\n",
                path, count, extra ? "nhieu hon" : "it hon");
        return -1;
    }
    return 0;
}

int write_bf16_file(const char *path, const char *header,
                    const bf16 *src, size_t count) {
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "Khong ghi duoc file: %s\n", path);
        return -1;
    }
    fprintf(fp, "%s\n", header);
    for (size_t k = 0; k < count; k++)
        fprintf(fp, "%04x\n", (unsigned)src[k].bits);
    if (fclose(fp) != 0) {
        fprintf(stderr, "Loi khi dong file: %s\n", path);
        return -1;
    }
    return 0;
}
