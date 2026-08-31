#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "mille/bfloat16.h"

_Static_assert(sizeof(float) == sizeof(uint32_t),
               "this test requires a 32-bit float");
_Static_assert(FLT_RADIX == 2, "this test requires binary floating point");

static int failures;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, \
                    #condition);                                               \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

static float f32_from_bits(uint32_t bits)
{
    float result;
    memcpy(&result, &bits, sizeof result);
    return result;
}

static uint32_t f32_to_bits(float value)
{
    uint32_t result;
    memcpy(&result, &value, sizeof result);
    return result;
}

static void test_fields(void)
{
    const bf16_t value = { .bits_ = 0xffffu };

    CHECK(bf16_sign(value) == 1u);
    CHECK(bf16_exponent(value) == 0xffu);
    CHECK(bf16_fraction(value) == 0x7fu);
}

static void test_classification(void)
{
    const bf16_t positive_zero = { .bits_ = 0x0000u };
    const bf16_t negative_zero = { .bits_ = 0x8000u };
    const bf16_t subnormal = { .bits_ = 0x0001u };
    const bf16_t normal = { .bits_ = 0x0080u };
    const bf16_t positive_inf = { .bits_ = 0x7f80u };
    const bf16_t negative_inf = { .bits_ = 0xff80u };
    const bf16_t nan = { .bits_ = 0x7fc1u };

    CHECK(bf16_is_zero(positive_zero));
    CHECK(bf16_is_zero(negative_zero));
    CHECK(!bf16_is_zero(subnormal));

    CHECK(bf16_is_subnormal(subnormal));
    CHECK(!bf16_is_subnormal(positive_zero));
    CHECK(!bf16_is_subnormal(normal));

    CHECK(bf16_is_normal(normal));
    CHECK(!bf16_is_normal(positive_zero));
    CHECK(!bf16_is_normal(subnormal));
    CHECK(!bf16_is_normal(positive_inf));
    CHECK(!bf16_is_normal(nan));

    CHECK(bf16_is_inf(positive_inf));
    CHECK(bf16_is_inf(negative_inf));
    CHECK(!bf16_is_inf(nan));
    CHECK(!bf16_is_inf(normal));

    CHECK(bf16_is_nan(nan));
    CHECK(!bf16_is_nan(positive_inf));
    CHECK(!bf16_is_nan(normal));

    CHECK(!bf16_signbit(positive_zero));
    CHECK(bf16_signbit(negative_zero));
    CHECK(bf16_signbit(negative_inf));
}

static void test_sign_operations(void)
{
    const bf16_t positive_one = { .bits_ = 0x3f80u };
    const bf16_t negative_one = { .bits_ = 0xbf80u };
    const bf16_t negative_zero = { .bits_ = 0x8000u };
    const bf16_t negative_nan = { .bits_ = 0xffc1u };

    CHECK(bf16_neg(positive_one).bits_ == 0xbf80u);
    CHECK(bf16_neg(negative_one).bits_ == 0x3f80u);
    CHECK(bf16_neg(negative_zero).bits_ == 0x0000u);

    CHECK(bf16_abs(positive_one).bits_ == 0x3f80u);
    CHECK(bf16_abs(negative_one).bits_ == 0x3f80u);
    CHECK(bf16_abs(negative_zero).bits_ == 0x0000u);
    CHECK(bf16_abs(negative_nan).bits_ == 0x7fc1u);

    CHECK(bf16_copysign(positive_one, negative_one).bits_ == 0xbf80u);
    CHECK(bf16_copysign(negative_one, positive_one).bits_ == 0x3f80u);
    CHECK(bf16_copysign(positive_one, negative_zero).bits_ == 0xbf80u);
}

static void test_f32_conversion(void)
{
    static const struct {
        uint32_t f32_bits;
        uint16_t bf16_bits;
    } from_f32_cases[] = {
        { 0x00000000u, 0x0000u }, /* +0 */
        { 0x80000000u, 0x8000u }, /* -0 */
        { 0x3f800000u, 0x3f80u }, /* 1.0 */
        { 0x3f807fffu, 0x3f80u }, /* below halfway */
        { 0x3f808000u, 0x3f80u }, /* halfway; retained bit is even */
        { 0x3f808001u, 0x3f81u }, /* above halfway */
        { 0x3f818000u, 0x3f82u }, /* halfway; retained bit is odd */
        { 0x00008000u, 0x0000u }, /* subnormal halfway to zero */
        { 0x00008001u, 0x0001u },
        { 0x7f7fffffu, 0x7f80u }, /* finite overflow rounds to +inf */
        { 0x7f800000u, 0x7f80u }, /* +inf */
        { 0xff800000u, 0xff80u }, /* -inf */
        { 0x7f800001u, 0x7fc0u }, /* canonical positive quiet NaN */
        { 0xff800001u, 0xffc0u }, /* canonical negative quiet NaN */
    };

    static const uint16_t to_f32_cases[] = {
        0x0000u, 0x8000u, 0x0001u, 0x3f80u, 0xbf80u, 0x7f80u, 0xff80u,
        0x7fc1u,
    };

    for (size_t i = 0; i < sizeof from_f32_cases / sizeof from_f32_cases[0];
         ++i) {
        const bf16_t result =
            bf16_from_f32(f32_from_bits(from_f32_cases[i].f32_bits));
        CHECK(result.bits_ == from_f32_cases[i].bf16_bits);
    }

    for (size_t i = 0; i < sizeof to_f32_cases / sizeof to_f32_cases[0]; ++i) {
        const bf16_t value = { .bits_ = to_f32_cases[i] };
        CHECK(f32_to_bits(bf16_to_f32(value)) ==
              ((uint32_t)to_f32_cases[i] << 16));
    }
}

int main(void)
{
    test_fields();
    test_classification();
    test_sign_operations();
    test_f32_conversion();

    if (failures != 0) {
        fprintf(stderr, "%d test assertion(s) failed\n", failures);
        return 1;
    }

    puts("bfloat16 tests passed");
    return 0;
}
