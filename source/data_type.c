#include "data_type.h"

float bf16_to_fp32(bf16 b) {
    uint32_t sign = ((uint32_t)(b.bits & 0x8000)) << 16;
    uint32_t exponent = ((uint32_t)(b.bits & 0x7F80)) << 16;
    uint32_t mantissa = ((uint32_t)(b.bits & 0x007F)) << 16;
    uint32_t fp32_bits = sign | exponent | mantissa;
    float result;
    memcpy(&result, &fp32_bits, sizeof(result));
    return result;
}
 

bf16 fp32_to_bf16(float f) {
    uint32_t fp32_bits;
    memcpy(&fp32_bits, &f, sizeof(fp32_bits));

    uint32_t sign     = (fp32_bits  & 0x80000000u) >> 31;   
    uint32_t exponent = (fp32_bits  & 0x7F800000u) >> 23;     
    uint32_t mantissa =  fp32_bits        & 0x7FFFFFu; 

    // 2. BF16 giữ 7 bit cao của mantissa, bỏ 16 bit thấp.
    uint32_t bf16_mantissa = mantissa >> 16;
    uint32_t discarded = mantissa & 0xFFFFu;

    if (exponent == 0xFFu) {
        // Infinity giữ nguyên. Với NaN, đặt bit quiet để tránh mất NaN.
        if (mantissa != 0)
            bf16_mantissa |= 0x40u;
    } else {
        // 3. RNE: nếu đúng nửa bước, chỉ tăng khi bit cuối là 1.
        uint32_t lsb = bf16_mantissa & 1u;

        if (discarded > 0x8000u ||
            (discarded == 0x8000u && lsb == 1u)) {

            ++bf16_mantissa;

            // Tràn 7 bit mantissa: chuyển bit nhớ sang exponent.
            if (bf16_mantissa == 0x80u) {
                bf16_mantissa = 0;
                ++exponent;
            }
        }
    }

    // 4. Ghép BF16: sign [15], exponent [14:7], mantissa [6:0].
    bf16 result;
    result.bits = (uint16_t)((sign << 15)
                           | (exponent << 7)
                           | bf16_mantissa);
    return result;
}
