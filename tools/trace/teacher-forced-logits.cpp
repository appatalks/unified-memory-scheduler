// Capture bounded full-vocabulary logits with identical teacher-forced tokens.
#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

static void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

struct Batch {
    llama_batch value = llama_batch_init(1, 0, 1);
    ~Batch() { llama_batch_free(value); }
};

struct CloseFile {
    void operator()(FILE * file) const noexcept { std::fclose(file); }
};

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: %s MODEL BACKEND_DIRECTORY OUTPUT GPU_LAYERS auto|off\n", argv[0]);
        return 2;
    }
    try {
        ggml_backend_load_all_from_path(argv[2]);
        llama_backend_init();
        char * end = nullptr;
        const long gpu_layers = std::strtol(argv[4], &end, 10);
        require(end && *end == '\0' && gpu_layers >= 0 && gpu_layers <= 256, "invalid GPU layer count");
        require(std::strcmp(argv[5], "auto") == 0 || std::strcmp(argv[5], "off") == 0,
                "invalid Flash Attention setting");
        ggml_backend_dev_t cpu_devices[] = {nullptr};
        ggml_backend_dev_t gpu_devices[] = {nullptr, nullptr};
        auto model_params = llama_model_default_params();
        if (gpu_layers) {
            gpu_devices[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            require(gpu_devices[0] && llama_supports_gpu_offload() &&
                    std::strncmp(ggml_backend_dev_name(gpu_devices[0]), "CUDA", 4) == 0,
                    "CUDA GPU backend unavailable");
            model_params.devices = gpu_devices;
        } else {
            model_params.devices = cpu_devices;
        }
        model_params.n_gpu_layers = static_cast<int32_t>(gpu_layers);
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], model_params), llama_model_free);
        require(model != nullptr, "model load failed");
        auto params = llama_context_default_params();
        params.n_ctx = 2048;
        params.n_batch = 128;
        params.n_ubatch = 128;
        params.n_seq_max = 1;
        params.n_threads = 8;
        params.n_threads_batch = 16;
        params.type_k = GGML_TYPE_F16;
        params.type_v = GGML_TYPE_F16;
        params.flash_attn_type = std::strcmp(argv[5], "off") == 0 ?
            LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        params.offload_kqv = gpu_layers > 0;
        params.op_offload = gpu_layers > 0;
        params.kv_unified = false;
        std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), params), llama_free);
        require(context != nullptr && llama_n_ctx_seq(context.get()) == 2048, "context initialization failed");
        const auto * vocabulary = llama_model_get_vocab(model.get());
        const int vocab_size = llama_vocab_n_tokens(vocabulary);
        const char * prompt = "Explain how caches use locality, cache lines, associativity, and replacement to "
                              "improve the performance of a computer system.";
        const int total = -llama_tokenize(vocabulary, prompt, std::strlen(prompt), nullptr, 0, true, true);
        require(total >= 16 && vocab_size > 0, "unexpected tokenizer output");
        std::vector<llama_token> tokens(total);
        require(llama_tokenize(vocabulary, prompt, std::strlen(prompt), tokens.data(), total, true, true) == total,
                "tokenization failed");
        constexpr int count = 16;
        std::unique_ptr<FILE, CloseFile> output(std::fopen(argv[3], "wbx"));
        require(output != nullptr, "cannot create logits output");
        const int32_t header[] = {count, vocab_size};
        require(std::fwrite(header, sizeof(int32_t), 2, output.get()) == 2 &&
                std::fwrite(tokens.data(), sizeof(llama_token), count, output.get()) == count,
                "cannot write logits header");
        Batch batch;
        for (int position = 0; position < count; ++position) {
            batch.value.n_tokens = 1;
            batch.value.token[0] = tokens[position];
            batch.value.pos[0] = position;
            batch.value.n_seq_id[0] = 1;
            batch.value.seq_id[0][0] = 0;
            batch.value.logits[0] = 1;
            require(llama_decode(context.get(), batch.value) == 0, "decode failed");
            const float * logits = llama_get_logits_ith(context.get(), 0);
            require(logits != nullptr, "missing logits");
            for (int index = 0; index < vocab_size; ++index)
                require(std::isfinite(logits[index]), "nonfinite logits");
            require(std::fwrite(logits, sizeof(float), vocab_size, output.get()) == size_t(vocab_size),
                    "cannot write logits");
        }
        require(std::fflush(output.get()) == 0, "cannot flush logits");
        std::printf("Captured %d positions and %d vocabulary logits with %ld GPU layers.\n",
                    count, vocab_size, gpu_layers);
        context.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Logit capture failed: %s\n", error.what());
        return 1;
    }
}
