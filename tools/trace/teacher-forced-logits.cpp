// Capture bounded full-vocabulary logits with identical teacher-forced tokens.
#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

static void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

struct Batch {
    llama_batch value = llama_batch_init(128, 0, 1);
    ~Batch() { llama_batch_free(value); }
};

struct CloseFile {
    void operator()(FILE * file) const noexcept { std::fclose(file); }
};

struct TensorTrace {
    std::unique_ptr<FILE, CloseFile> file;
    int position = 0;
    bool failed = false;

    static bool evaluate(ggml_tensor * tensor, bool ask, void * user) {
        auto & trace = *static_cast<TensorTrace *>(user);
        const size_t length = std::strlen(tensor->name);
        const bool selected = trace.position == 0 && tensor->type == GGML_TYPE_F32 &&
            length >= 2 && std::strcmp(tensor->name + length - 2, "-0") == 0 &&
            ggml_nelements(tensor) <= 1000000;
        if (ask || !selected) return selected;
        std::vector<uint8_t> raw(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
        std::vector<float> dense(ggml_nelements(tensor));
        for (size_t index = 0; index < dense.size(); ++index) {
            size_t remaining = index, offset = 0;
            for (int dimension = 0; dimension < 4; ++dimension) {
                offset += (remaining % tensor->ne[dimension]) * tensor->nb[dimension];
                remaining /= tensor->ne[dimension];
            }
            std::memcpy(&dense[index], raw.data() + offset, sizeof(float));
        }
        const uint32_t size = static_cast<uint32_t>(length);
        if (std::fwrite(&size, sizeof(size), 1, trace.file.get()) != 1 ||
            std::fwrite(tensor->name, 1, length, trace.file.get()) != length ||
            std::fwrite(tensor->ne, sizeof(int64_t), 4, trace.file.get()) != 4 ||
            std::fwrite(dense.data(), sizeof(float), dense.size(), trace.file.get()) != dense.size()) {
            std::fprintf(stderr, "Tensor trace write failed.\n");
            trace.failed = true;
            return false;
        }
        return true;
    }
};

int main(int argc, char ** argv) {
    if (argc != 6 && argc != 8 && argc != 11 && argc != 12 && argc != 13) {
        std::fprintf(stderr, "Usage: %s MODEL BACKEND_DIRECTORY OUTPUT GPU_LAYERS auto|off [CACHE_MIB CPU_EXPERTS [PROMPT_FILE TOKEN_COUNT PREFILL [text|token-ids [f16|f32]]]]\n", argv[0]);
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
        long cache_mib = 0;
        bool cpu_experts = false;
        if (argc >= 8) {
            cache_mib = std::strtol(argv[6], &end, 10);
            require(end && *end == '\0' && cache_mib >= 0 && cache_mib <= 65536, "invalid expert cache size");
            require(std::strcmp(argv[7], "0") == 0 || std::strcmp(argv[7], "1") == 0, "invalid CPU expert flag");
            cpu_experts = std::strcmp(argv[7], "1") == 0;
            require(!cache_mib || (gpu_layers > 0 && cpu_experts), "cache requires GPU offload and CPU experts");
        }
        ggml_backend_dev_t cpu_devices[] = {nullptr};
        ggml_backend_dev_t gpu_devices[] = {nullptr, nullptr};
        auto model_params = llama_model_default_params();
        llama_model_tensor_buft_override overrides[] = {
            {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr}
        };
        if (cpu_experts) model_params.tensor_buft_overrides = overrides;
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
        const bool f32_kv = argc == 13 && std::strcmp(argv[12], "f32") == 0;
        require(argc != 13 || f32_kv || std::strcmp(argv[12], "f16") == 0, "invalid KV precision");
        params.type_k = f32_kv ? GGML_TYPE_F32 : GGML_TYPE_F16;
        params.type_v = f32_kv ? GGML_TYPE_F32 : GGML_TYPE_F16;
        params.flash_attn_type = std::strcmp(argv[5], "off") == 0 ?
            LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        params.offload_kqv = gpu_layers > 0;
        params.op_offload = gpu_layers > 0;
        params.kv_unified = false;
        params.moe_cache_size = static_cast<size_t>(cache_mib) * 1024 * 1024;
        TensorTrace trace;
        if (const char * path = std::getenv("SYNAPSE_RESEARCH_TRACE")) {
            trace.file.reset(std::fopen(path, "wbx"));
            require(trace.file != nullptr, "cannot create tensor trace");
            params.cb_eval = TensorTrace::evaluate;
            params.cb_eval_user_data = &trace;
        }
        std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), params), llama_free);
        require(context != nullptr && llama_n_ctx_seq(context.get()) == 2048, "context initialization failed");
        const auto * vocabulary = llama_model_get_vocab(model.get());
        const int vocab_size = llama_vocab_n_tokens(vocabulary);
        std::string prompt = "Explain how caches use locality, cache lines, associativity, and replacement to "
                             "improve the performance of a computer system.";
        int count = 16;
        int prefill = 1;
        if (argc >= 11) {
            std::ifstream input(argv[8], std::ios::binary);
            require(input.good(), "cannot read prompt file");
            prompt.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
            require(prompt.size() <= 65536 && !input.bad(), "invalid prompt file");
            const long requested = std::strtol(argv[9], &end, 10);
            require(end && *end == '\0' && requested >= 16 && requested <= 512, "invalid token count");
            count = static_cast<int>(requested);
            const long requested_prefill = std::strtol(argv[10], &end, 10);
            require(end && *end == '\0' && requested_prefill >= 1 && requested_prefill <= 128 &&
                    requested_prefill < count, "invalid prefill count");
            prefill = static_cast<int>(requested_prefill);
        }
        std::vector<llama_token> tokens;
        require(argc < 12 || std::strcmp(argv[11], "token-ids") == 0 || std::strcmp(argv[11], "text") == 0,
                "invalid explicit token mode");
        if (argc >= 12 && std::strcmp(argv[11], "token-ids") == 0) {
            std::istringstream input(prompt);
            int64_t token;
            while (input >> token) {
                require(token >= 0 && token < vocab_size, "explicit token outside vocabulary");
                tokens.push_back(static_cast<llama_token>(token));
            }
            require(input.eof(), "invalid explicit token input");
        } else {
            const int total = -llama_tokenize(vocabulary, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
            require(total >= count && vocab_size > 0, "unexpected tokenizer output");
            tokens.resize(total);
            require(llama_tokenize(vocabulary, prompt.c_str(), prompt.size(), tokens.data(), total, true, true) == total,
                    "tokenization failed");
        }
        require(tokens.size() >= static_cast<size_t>(count), "not enough input tokens");
        std::unique_ptr<FILE, CloseFile> output(std::fopen(argv[3], "wbx"));
        require(output != nullptr, "cannot create logits output");
        const int32_t header[] = {count, vocab_size};
        require(std::fwrite(header, sizeof(int32_t), 2, output.get()) == 2 &&
                std::fwrite(tokens.data(), sizeof(llama_token), count, output.get()) == count,
                "cannot write logits header");
        Batch batch;
        for (int position = 0; position < count;) {
            trace.position = position;
            const int size = position == 0 ? prefill : 1;
            batch.value.n_tokens = size;
            for (int index = 0; index < size; ++index) {
                batch.value.token[index] = tokens[position + index];
                batch.value.pos[index] = position + index;
                batch.value.n_seq_id[index] = 1;
                batch.value.seq_id[index][0] = 0;
                batch.value.logits[index] = 1;
            }
            require(llama_decode(context.get(), batch.value) == 0, "decode failed");
            require(!trace.failed, "tensor trace failed");
            for (int row = 0; row < size; ++row) {
                const float * logits = llama_get_logits_ith(context.get(), row);
                require(logits != nullptr, "missing logits");
                for (int index = 0; index < vocab_size; ++index)
                    require(std::isfinite(logits[index]), "nonfinite logits");
                require(std::fwrite(logits, sizeof(float), vocab_size, output.get()) == size_t(vocab_size),
                        "cannot write logits");
            }
            position += size;
        }
        require(std::fflush(output.get()) == 0, "cannot flush logits");
        require(!trace.file || std::fflush(trace.file.get()) == 0, "cannot flush tensor trace");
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
