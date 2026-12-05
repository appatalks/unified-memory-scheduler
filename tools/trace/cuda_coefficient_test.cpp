#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    try {
        ggml_backend_load_all_from_path(argv[1]);
        auto device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        require(device != nullptr, "CUDA device missing");
        auto backend = ggml_backend_dev_init(device, nullptr);
        require(backend != nullptr, "CUDA backend initialization failed");
        constexpr int columns = 2048, rows = 8, experts = 4;
        for (ggml_type type : {GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
                              GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_XXS,
                              GGML_TYPE_IQ2_S, GGML_TYPE_MXFP4}) {
            for (bool indexed : {false, true}) {
                auto context = ggml_init({16 * 1024 * 1024, nullptr, true});
                require(context != nullptr, "GGML context missing");
                auto weights = ggml_new_tensor_3d(context, type, columns, rows, indexed ? experts : 1);
                auto input = ggml_new_tensor_3d(context, GGML_TYPE_F32, columns, 1, 1);
                auto ids = ggml_new_tensor_2d(context, GGML_TYPE_I32, 2, 1);
                auto output = indexed ? ggml_mul_mat_id(context, weights, input, ids) : ggml_mul_mat(context, weights, input);
                auto graph = ggml_new_graph_custom(context, 64, false);
                ggml_build_forward_expand(graph, output);
                auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
                require(buffer != nullptr, "CUDA allocation failed");
                const auto * format = ggml_get_type_traits(type);
                std::vector<float> original(columns * rows * (indexed ? experts : 1)), decoded(original.size());
                std::vector<uint8_t> stored(ggml_nbytes(weights));
                std::vector<float> values(columns), importance(columns, 1.0f);
                for (size_t i = 0; i < original.size(); ++i) original[i] = float(int(i % 43) - 21) / 16;
                for (int i = 0; i < columns; ++i) values[i] = float(i % 53 - 26) / 31 + 0.0007f;
                const float * imatrix = type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ2_S ?
                    importance.data() : nullptr;
                ggml_quantize_chunk(type, original.data(), stored.data(), 0, rows * (indexed ? experts : 1), columns, imatrix);
                format->to_float(stored.data(), decoded.data(), decoded.size());
                const int32_t selected[] = {3, 1};
                ggml_backend_tensor_set(weights, stored.data(), 0, stored.size());
                ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
                ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
                require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA graph execution failed");
                std::vector<float> actual(rows * (indexed ? 2 : 1));
                ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
                double maximum = 0;
                for (int expert = 0; expert < (indexed ? 2 : 1); ++expert) {
                    for (int row = 0; row < rows; ++row) {
                        const int block = indexed ? selected[expert] : 0;
                        double expected = 0;
                        for (int col = 0; col < columns; ++col)
                            expected += double(decoded[(block * rows + row) * columns + col]) * values[col];
                        maximum = std::max(maximum, std::abs(double(actual[expert * rows + row]) - float(expected)));
                    }
                }
                std::printf("{\"type\":\"%s\",\"indexed\":%s,\"max_absolute\":%.9g}\n",
                            format->type_name, indexed ? "true" : "false", maximum);
                require(maximum < 0.0001, "CUDA result differs from original decoded coefficients");
                ggml_backend_buffer_free(buffer);
                ggml_free(context);
            }
        }
        ggml_backend_free(backend);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
