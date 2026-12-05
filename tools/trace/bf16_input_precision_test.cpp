#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

int main() {
    try {
        const char * flag = std::getenv("GGML_CPU_BF16_F32");
        const char * reference = std::getenv("GGML_CPU_REFERENCE_F32");
        const bool full_reference = reference && std::strcmp(reference, "1") == 0;
        const bool precise = (flag && std::strcmp(flag, "1") == 0) || full_reference;
        const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_BF16);
        if (traits->vec_dot_type != (precise ? GGML_TYPE_F32 : GGML_TYPE_BF16)) {
            throw std::runtime_error("CPU BF16 input precision does not match the explicit mode.");
        }
        for (int count : {512, 2048, 4096, 8192}) {
            std::vector<ggml_bf16_t> weights(count), rounded(count);
            std::vector<float> states(count);
            double expected = 0;
            for (int i = 0; i < count; ++i) {
                weights[i] = ggml_fp32_to_bf16(float(i % 37 - 18) / 32);
                states[i] = float(i % 53 - 26) / 31 + 0.0007f;
                rounded[i] = ggml_fp32_to_bf16(states[i]);
                expected += double(ggml_bf16_to_fp32(weights[i])) *
                            (precise ? states[i] : ggml_bf16_to_fp32(rounded[i]));
            }
            float actual;
            traits->vec_dot(count, &actual, 0, weights.data(), 0,
                            precise ? static_cast<const void *>(states.data()) :
                                      static_cast<const void *>(rounded.data()), 0, 1);
            const double error = std::abs(double(actual) - float(expected));
            if (!std::isfinite(actual) || error > 0.00001) {
                throw std::runtime_error("BF16 dot product differs from its independent scalar reference.");
            }
            std::printf("{\"elements\":%d,\"f32_inputs\":%s,\"max_absolute\":%.9g,\"passed\":true}\n",
                        count, precise ? "true" : "false", error);
        }
        if (full_reference) {
            constexpr int count = 2048;
            std::vector<float> original(count), decoded(count), states(count), importance(count, 1.0f);
            for (int i = 0; i < count; ++i) {
                original[i] = float(i % 37 - 18) / 32;
                states[i] = float(i % 53 - 26) / 31 + 0.0007f;
            }
            for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
                                  GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_MXFP4}) {
                const auto * format = ggml_get_type_traits(type);
                std::vector<uint8_t> stored(count / format->blck_size * format->type_size);
                const float * imatrix = type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ2_S ?
                    importance.data() : nullptr;
                ggml_quantize_chunk(type, original.data(), stored.data(), 0, 1, count, imatrix);
                format->to_float(stored.data(), decoded.data(), count);
                double expected = 0;
                for (int i = 0; i < count; ++i) expected += double(decoded[i]) * states[i];
                float actual;
                const auto * cpu = ggml_get_type_traits_cpu(type);
                if (cpu->vec_dot_type != GGML_TYPE_F32) throw std::runtime_error("Quantized reference rounded inputs.");
                cpu->vec_dot(count, &actual, 0, stored.data(), 0, states.data(), 0, 1);
                if (std::abs(double(actual) - float(expected)) > 0.00001) {
                    throw std::runtime_error("Quantized reference differs from decoded F32 coefficients.");
                }
                std::printf("{\"type\":\"%s\",\"elements\":%d,\"passed\":true}\n", format->type_name, count);
            }
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
