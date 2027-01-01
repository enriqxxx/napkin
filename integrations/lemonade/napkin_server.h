// Copyright (c) NAPKIN Contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Ready-to-upstream Lemonade Server backend wrapper for NAPKIN
// (NPU + APU Persistent Kernel INference on AMD Ryzen AI RDNA 3.5 + XDNA 2).
//
// Target locations in github.com/lemonade-sdk/lemonade:
//   - src/cpp/include/lemon/backends/napkin/napkin_server.h
//   - src/cpp/server/backends/napkin/napkin_server.cpp

#pragma once

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

#include "lemon/backend_manager.h"
#include "lemon/backend_spec.h"
#include "lemon/model_manager.h"
#include "lemon/recipe_options.h"
#include "lemon/wrapped_server.h"

namespace lemon {
namespace backends {

namespace napkin {

// Returns the static self-describing BackendSpec for the "napkin" recipe.
const BackendSpec* spec();

// Factory invoked by Lemonade's BackendRegistry when loading a "napkin" model.
std::unique_ptr<WrappedServer> create(const BackendContext& ctx);

}  // namespace napkin

class NapkinServer final : public WrappedServer {
public:
    explicit NapkinServer(const BackendContext& ctx);

    NapkinServer(const std::string& log_level,
                 ModelManager* model_manager,
                 BackendManager* backend_manager = nullptr);

    ~NapkinServer() override;

    // Installs or verifies the local NAPKIN CLI installation.
    void install(const std::string& backend = "");

    // Delegates checkpoint download and streaming Quark/QAT preparation to `napkin pull`.
    std::string download_model(const std::string& checkpoint,
                               const std::string& mmproj = "",
                               bool do_not_upgrade = false);

    // Validates `napkin doctor --json` (Unified Host Memory Mode, ROCm, XDNA 2 NPU),
    // allocates an ephemeral loopback port via choose_port(), launches
    // `napkin serve <model> --lemonade --host 127.0.0.1 --port <port>`, and waits for /health.
    void load(const std::string& model_name,
              const ModelInfo& model_info,
              const RecipeOptions& options,
              bool do_not_upgrade = false) override;

    // Stops the `napkin serve --lemonade` subprocess and guarantees all `napkin-resident`
    // daemons have released unified GPU/RAM memory and XDNA 2 NPU hardware contexts.
    void unload() override;

    // OpenAI-compatible JSON endpoints proxied to the managed NAPKIN HTTP server.
    nlohmann::json chat_completion(const nlohmann::json& request) override;
    nlohmann::json completion(const nlohmann::json& request) override;
    nlohmann::json responses(const nlohmann::json& request) override;
    nlohmann::json list_models();
    nlohmann::json health();

    // Streaming SSE forwarding helpers for `/v1/chat/completions`, `/v1/completions`,
    // and `/v1/responses` when called from `lemond`'s HTTP streaming router.
    void forward_streaming_post(const std::string& endpoint_path,
                                const std::string& request_body,
                                httplib::DataSink& sink);

    // Resolves the `napkin` executable path (env override, BackendManager path, or system PATH).
    static std::string resolve_napkin_executable(BackendManager* backend_manager = nullptr);

    // Tokenizes `napkin_args` from RecipeOptions while rejecting flags owned by `lemond`.
    static std::vector<std::string> parse_extra_napkin_args(const std::string& raw_args);

private:
    struct SubprocessResult {
        int exit_code = -1;
        std::string stdout_text;
        std::string stderr_text;
    };

    static SubprocessResult run_command_capture(const std::string& program,
                                                const std::vector<std::string>& args);

    nlohmann::json verify_machine_readiness(const std::string& napkin_exe,
                                            const std::string& target_model) const;

    nlohmann::json forward_json_post(const std::string& endpoint_path,
                                     const nlohmann::json& payload) const;

    nlohmann::json forward_json_get(const std::string& endpoint_path) const;

    BackendManager* backend_manager_ = nullptr;
    std::string napkin_executable_;
    std::string loaded_model_target_;
};

}  // namespace backends
}  // namespace lemon
