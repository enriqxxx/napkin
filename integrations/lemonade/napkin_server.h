#pragma once

#include "lemon/backends/backend_registry.h"
#include "lemon/backends/backend_utils.h"
#include "lemon/backends/openai_proxy_server.h"

#include <memory>
#include <string>
#include <vector>

namespace lemon {
namespace backends {

class NapkinServer : public OpenAIProxyServer {
public:
    static InstallParams get_install_params(const std::string& backend, const std::string& version);

    NapkinServer(const std::string& log_level, ModelManager* model_manager,
                 BackendManager* backend_manager);
    ~NapkinServer() override;

    void load(const std::string& model_name, const ModelInfo& model_info,
              const RecipeOptions& options, bool do_not_upgrade = false) override;
    void unload() override;

protected:
    std::string served_model_name() const override { return checkpoint_; }
    bool stream_usage() const override { return true; }

private:
    void stop_resident();

    std::string checkpoint_;
    bool owns_resident_ = false;
};

namespace napkin {
// `napkin serve`'s arguments. NAPKIN resolves the Hugging Face repository to its
// own model. A `ctx_size` of 0 or less leaves the context to NAPKIN, which picks
// the largest profile that fits the machine.
std::vector<std::string> build_server_argv(const std::string& checkpoint, int ctx_size, int port,
                                           const std::string& napkin_args);

std::unique_ptr<WrappedServer> create(const BackendContext& ctx);
const BackendSpec* spec();
const BackendOps* ops();
constexpr uint32_t capabilities() { return capability_mask_of<NapkinServer>(); }
}  // namespace napkin

}  // namespace backends
}  // namespace lemon
