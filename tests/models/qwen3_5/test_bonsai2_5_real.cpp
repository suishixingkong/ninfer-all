// The Ternary Bonsai 2.5 artifact: T5_G128_FP16 projections (and Q4/Q5 shares) over the Qwen3.5
// dense geometry, with an MTP head. Skips without NINFER_TEST_ARTIFACT. What it settles is that the
// native T5 row-split path loads, prefill runs over a multi-chunk prompt, and greedy decode is
// deterministic -- the things a format change can break without a unit test noticing.
#include "guarded_main.h"
#include "ninfer/engine.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int run() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }

    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.max_context   = 4096;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    ninfer::Engine engine(options);

    const auto metadata = engine.model_metadata();
    if (metadata.model_id.find("bonsai") == std::string::npos) {
        std::cerr << "not a Bonsai artifact: model_id=" << metadata.model_id << '\n';
        return 1;
    }
    if (metadata.weights_id.find("t5_g128_fp16") == std::string::npos) {
        std::cerr << "the artifact carries no T5_G128_FP16 tensor: weights_id=" << metadata.weights_id
                  << '\n';
        return 1;
    }

    auto greedy = [](std::uint32_t outputs, bool reuse) {
        ninfer::RequestOptions request;
        request.execution.requested_output_tokens = outputs;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = reuse;
        request.stop.include_model_defaults       = false;
        return request;
    };

    // A short answer, twice: greedy decode must be bit-stable across separate requests.
    const std::string question = "What is 2 + 2? Answer with the number only.";
    const auto first  = engine.generate(engine.prepare_tokens(engine.tokenize_text(question)), greedy(16, false));
    const auto second = engine.generate(engine.prepare_tokens(engine.tokenize_text(question)), greedy(16, false));
    if (first.generated_token_ids.empty() || second.generated_token_ids.empty()) {
        std::cerr << "the short request generated no tokens\n";
        return 1;
    }
    if (first.generated_token_ids != second.generated_token_ids) {
        std::cerr << "greedy decode is not deterministic: " << first.generated_token_ids.size()
                  << " vs " << second.generated_token_ids.size() << " tokens\n";
        return 1;
    }

    // A multi-chunk prefill over the T5 projections, then a longer decode.
    std::string long_prompt;
    for (int i = 0; i < 60; ++i) {
        long_prompt += "The ternary projections of this model are stored in row-split planes. ";
    }
    const auto long_run = engine.generate(engine.prepare_tokens(engine.tokenize_text(long_prompt)), greedy(48, false));
    if (long_run.generated_token_ids.size() < 16) {
        std::cerr << "the long request generated " << long_run.generated_token_ids.size()
                  << " tokens\n";
        return 1;
    }
    for (const auto id : long_run.generated_token_ids) {
        if (id < 0) {
            std::cerr << "a generated token id is negative\n";
            return 1;
        }
    }

    std::cout << "OK Bonsai2.5 (" << metadata.model_id << ", " << metadata.weights_id << "): "
              << first.generated_token_ids.size() << " + " << long_run.generated_token_ids.size()
              << " tokens\n";
    return 0;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
