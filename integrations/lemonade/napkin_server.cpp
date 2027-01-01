#include "lemon/backends/napkin/napkin_server.h"

#include "lemon/backend_manager.h"
#include "lemon/backends/backend_ops.h"
#include "lemon/backends/backend_utils.h"
#include "lemon/backends/napkin/napkin.h"
#include "lemon/error_types.h"
#include "lemon/model_manager.h"
#include "lemon/utils/custom_args.h"
#include "lemon/utils/path_utils.h"
#include "lemon/utils/process_manager.h"

#include <lemon/utils/aixlog.hpp>

#include <chrono>
#include <mutex>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <utility>

namespace lemon {
namespace backends {

namespace {

constexpr const char* kBackend = "system";
// The largest model keeps more than 60 GiB resident, read from disk on a cold start.
constexpr long kLoadTimeoutSeconds = 1800;
constexpr int kQueryTimeoutSeconds = 60;
constexpr int kStopTimeoutSeconds = 120;
// Lemonade asks for every model of a listing in turn.
constexpr std::chrono::seconds kReadyModelsLifetime{10};

struct CommandResult {
    int exit_code = -1;
    std::string output;
};

CommandResult run_napkin(const std::vector<std::string>& args, int timeout_seconds,
                         bool capture_stderr) {
    CommandResult result;
    result.exit_code = utils::ProcessManager::run_process_with_output(
        napkin::descriptor.binary, args,
        [&result](const std::string& line) {
            result.output += line + "\n";
            return true;
        },
        "", timeout_seconds, capture_stderr);
    return result;
}

// The fix for a machine whose unified memory is not set up, or "" when the memory
// is not what stopped NAPKIN.
std::string memory_remediation() {
    const CommandResult doctor = run_napkin({"doctor", "--json"}, kQueryTimeoutSeconds, false);
    const json report = json::parse(doctor.output, nullptr, false);
    if (!report.is_object() || report.value("unified_memory_ok", true)) return "";
    return report.value("remediation", std::string());
}

class NapkinOps : public BackendOps {
public:
    std::string resolve_checkpoint_path(const ModelInfo&,
                                        const CheckpointResolveContext& ctx) const override {
        // NAPKIN keeps the weights in its own folder and takes the repository name.
        return ctx.checkpoint;
    }

    std::optional<int64_t> auto_context_tokens(const ModelInfo&, const RecipeOptions&, double,
                                               double) const override {
        return -1;  // NAPKIN picks the largest profile it measured for the machine
    }

    bool is_downloaded(const ModelInfo& info, const BackendOpsContext&) const override {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = std::chrono::steady_clock::now();
        if (!listed_ || now - listed_at_ > kReadyModelsLifetime) {
            ready_ = ready_checkpoints();
            listed_at_ = std::chrono::steady_clock::now();
            listed_ = true;
        }
        return ready_.count(info.checkpoint()) != 0;
    }

    void download_model(const ModelInfo& info, bool, DownloadProgressCallback progress,
                        const BackendOpsContext& ctx) const override {
        if (utils::find_executable_in_path(napkin::descriptor.binary).empty()) {
            throw std::runtime_error(napkin::descriptor.binary + " not found in PATH");
        }

        static const std::regex kBytes(R"(([0-9.]+) / ([0-9.]+) GB)");
        DownloadProgress state;
        state.file = info.checkpoint();
        state.file_index = 1;
        state.total_files = 1;
        std::string last_line;
        bool cancelled = false;
        const int exit_code = utils::ProcessManager::run_process_with_output(
            napkin::descriptor.binary, {"pull", info.checkpoint(), "--yes"},
            [&](const std::string& line) {
                std::smatch match;
                if (std::regex_search(line, match, kBytes)) {
                    const double done = std::stod(match[1].str());
                    const double total = std::stod(match[2].str());
                    state.bytes_downloaded = static_cast<size_t>(done * 1e9);
                    state.bytes_total = static_cast<size_t>(total * 1e9);
                    state.percent = total > 0 ? static_cast<int>(done * 100 / total) : 0;
                } else {
                    LOG(INFO, "Napkin") << line << std::endl;
                    last_line = line;
                }
                cancelled = ctx.cancel.cancelled() || (progress && !progress(state));
                return !cancelled;
            });
        forget_ready_models();

        if (cancelled) {
            throw std::runtime_error("Download cancelled");
        }
        if (exit_code != 0) {
            throw std::runtime_error("napkin pull failed for " + info.checkpoint() + " (exit code " +
                                     std::to_string(exit_code) + "): " + last_line);
        }
        if (progress) {
            state.percent = 100;
            state.complete = true;
            (void)progress(state);
        }
    }

    void remove_self_managed_model(const ModelInfo& info) const override {
        throw UnsupportedOperationException(
            "Deleting " + info.checkpoint(),
            "NAPKIN, which keeps its weights in the folder 'napkin config' prints");
    }

    bool invalidates_cache_after_download() const override { return true; }

private:
    static std::set<std::string> ready_checkpoints() {
        std::set<std::string> ready;
        if (utils::find_executable_in_path(napkin::descriptor.binary).empty()) return ready;
        const CommandResult listing =
            run_napkin({"lemonade", "models-json", "--ready"}, kQueryTimeoutSeconds, false);
        const json models = json::parse(listing.output, nullptr, false);
        if (listing.exit_code != 0 || !models.is_object()) {
            LOG(WARNING, "Napkin") << "napkin lemonade models-json --ready failed (exit code "
                                   << listing.exit_code << ")" << std::endl;
            return ready;
        }
        for (const auto& [name, model] : models.items()) {
            (void)name;
            ready.insert(model.at("checkpoint").get<std::string>());
        }
        return ready;
    }

    void forget_ready_models() const {
        std::lock_guard<std::mutex> lock(mutex_);
        listed_ = false;
    }

    mutable std::mutex mutex_;
    mutable std::set<std::string> ready_;
    mutable std::chrono::steady_clock::time_point listed_at_;
    mutable bool listed_ = false;
};

}  // namespace

namespace napkin {

std::vector<std::string> build_server_argv(const std::string& checkpoint, int ctx_size, int port,
                                           const std::string& napkin_args) {
    // --lemonade makes NAPKIN unload its resident weights when the server exits.
    std::vector<std::string> argv = {
        "serve", checkpoint,
        "--lemonade",
        "--host", "127.0.0.1",
        "--port", std::to_string(port),
    };
    if (ctx_size > 0) {
        argv.insert(argv.end(), {"--context", std::to_string(ctx_size)});
    }
    if (!napkin_args.empty()) {
        const std::string validation_error =
            utils::validate_custom_args(napkin_args, reserved_custom_arg_flags());
        if (!validation_error.empty()) {
            throw std::invalid_argument("Invalid custom napkin arguments:\n" + validation_error);
        }
        const std::vector<std::string> custom_args = utils::parse_custom_args(napkin_args);
        argv.insert(argv.end(), custom_args.begin(), custom_args.end());
    }
    return argv;
}

}  // namespace napkin

InstallParams NapkinServer::get_install_params(const std::string& backend, const std::string&) {
    if (backend == kBackend) return {};
    throw std::runtime_error("napkin:" + backend + " has no release download");
}

NapkinServer::NapkinServer(const std::string& log_level, ModelManager* model_manager,
                           BackendManager* backend_manager)
    : OpenAIProxyServer("napkin", log_level, model_manager, backend_manager) {}

NapkinServer::~NapkinServer() {
    unload();
}

void NapkinServer::load(const std::string& model_name, const ModelInfo& model_info,
                        const RecipeOptions& options, bool) {
    LOG(INFO, "Napkin") << "Loading model: " << model_name << std::endl;

    backend_manager_->install_backend(napkin::descriptor.recipe, kBackend);

    checkpoint_ = model_info.checkpoint();
    const int ctx_size = options.get_option("ctx_size");
    device_type_ = napkin::descriptor.default_device;
    port_ = choose_port();

    ServerCommand command;
    command.program = BackendUtils::get_backend_binary_path(*napkin::spec(), kBackend);
    command.args = napkin::build_server_argv(checkpoint_, ctx_size, port_,
                                             options.get_option("napkin_args"));
    command.port = port_;
    command.ready_endpoint = "/health";

    try {
        start_server(std::make_unique<NativeProcess>(
                         ProcessOutput{(log_level_ == "info") || is_debug(), true}),
                     command, kLoadTimeoutSeconds);
    } catch (const std::exception&) {
        if (load_cancelled()) {
            owns_resident_ = true;
            stop_resident();
            throw;
        }
        const std::string remediation = memory_remediation();
        if (!remediation.empty()) throw ConfigurationException(remediation);
        throw;
    }
    owns_resident_ = true;
    LOG(DEBUG, "Napkin") << "Model loaded on port " << get_backend_port() << std::endl;
}

void NapkinServer::unload() {
    stop_server();
    stop_resident();
}

// The weights live in a separate process that outlives `napkin serve` when the
// server is killed instead of closed, which is how Windows ends a child.
void NapkinServer::stop_resident() {
    if (!std::exchange(owns_resident_, false)) return;
    try {
        const CommandResult stop = run_napkin({"resident", "--stop"}, kStopTimeoutSeconds, true);
        if (stop.exit_code != 0) {
            LOG(ERROR, "Napkin") << "napkin resident --stop failed (exit code " << stop.exit_code
                                 << "): " << stop.output << std::endl;
        }
    } catch (const std::exception& e) {
        LOG(ERROR, "Napkin") << "napkin resident --stop failed: " << e.what() << std::endl;
    }
}

namespace napkin {

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) {
    return make_server<NapkinServer>(ctx);
}

const BackendSpec* spec() {
    return make_spec<NapkinServer>(descriptor);
}

const BackendOps* ops() {
    return single_ops<NapkinOps>();
}

}  // namespace napkin
}  // namespace backends
}  // namespace lemon
