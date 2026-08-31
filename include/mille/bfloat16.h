#pragma once 
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include <float.h>

typedef struct bfloat16 
{
    uint16_t bits_;
} bf16_t;

static inline bf16_t bf16_from_f32(float x)
{
    uint32_t buffer;
    memcpy(&buffer,&x,sizeof(uint32_t));

    const uint32_t f32_exponent = buffer & 0x7f800000u;
    const uint32_t f32_fraction = buffer & 0x007fffffu;

    if (f32_exponent == 0x7f800000u && f32_fraction != 0)
    {
        return (bf16_t){.bits_ = (uint16_t)(((buffer >> 16) & 0x8000u) | 0x7fc0u)};
    }
    buffer += 0x7fffu + ((buffer >> 16) & 1u);

    return (bf16_t){.bits_ = (uint16_t)(buffer >> 16)};
}

static inline float bf16_to_f32(bf16_t x)
{
    uint32_t buffer = (uint32_t)x.bits_ << 16;
    float result;

    memcpy(&result,&buffer, sizeof(float));
    return result;
}

static inline uint32_t bf16_sign(bf16_t x)
{
    uint32_t result = (uint32_t)(x.bits_ & 0x8000u);
    result = result >> 15;
    return result;
}

static inline uint32_t bf16_exponent(bf16_t x)
{
    uint32_t result = (uint32_t)(x.bits_ & 0x7F80u);
    result = result >> 7;
    return result;
}

static inline uint32_t bf16_fraction(bf16_t x)
{
    uint32_t result = (uint32_t)(x.bits_ & 0x007Fu);
    return result;
}

static inline bool bf16_is_zero(bf16_t x)
{   
    return (x.bits_ & 0x7FFFu) == 0u;
}

static inline bool bf16_is_subnormal(bf16_t x)
{
    return ((x.bits_ & 0x7F80u) == 0u) && ((x.bits_ & 0x007F) != 0u);
}

static inline bool bf16_is_normal(bf16_t x)
{
    const uint32_t exponent = bf16_exponent(x);
    return exponent != 0u && exponent != 0xffu;
}

static inline bool bf16_is_inf(bf16_t x)
{
    return ((x.bits_ & 0x7FFFu) == 0x7F80u);
}

static inline bool bf16_is_nan(bf16_t x)
{
    return ((x.bits_ & 0x7F80u) == 0x7F80u) && ((x.bits_ & 0x007F) != 0u);
}

static inline bool bf16_signbit(bf16_t x)
{
    return (x.bits_ & 0x8000u) != 0u;
}

static inline bf16_t bf16_neg(bf16_t x)
{
    x.bits_ ^= 0x8000u;
    return x;
}

static inline bf16_t bf16_abs(bf16_t x)
{
    x.bits_ &= 0x7FFFu;
    return x;
}

static inline bf16_t bf16_copysign(bf16_t magnitude, bf16_t sign)
{
    uint16_t result_sign = sign.bits_ & 0x8000u;
    uint16_t result_number = magnitude.bits_ & 0x7FFFu;
    bf16_t result = (bf16_t){.bits_ = result_sign | result_number};
    return result;
}