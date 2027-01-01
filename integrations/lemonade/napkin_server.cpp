// Copyright (c) NAPKIN Contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Ready-to-upstream Lemonade Server backend implementation for NAPKIN.

#include "lemon/backends/napkin/napkin_server.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace lemon {
namespace backends {

namespace {

constexpr const char* kLoopbackHost = "127.0.0.1";
constexpr int kConnectTimeoutSeconds = 10;
constexpr int kInferenceReadTimeoutSeconds = 3600;

std::string get_env_string(const char* name) {
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string();
}

bool is_executable_file(const fs::path& candidate) {
    std::error_code ec;
    if (!fs::exists(candidate, ec) || !fs::is_regular_file(candidate, ec)) {
        return false;
    }
#ifdef _WIN32
    return true;
#else
    return ::access(candidate.c_str(), X_OK) == 0;
#endif
}

std::vector<std::string> split_search_path(const std::string& raw_path) {
    std::vector<std::string> entries;
#ifdef _WIN32
    constexpr char kDelimiter = ';';
#else
    constexpr char kDelimiter = ':';
#endif
    std::stringstream ss(raw_path);
    std::string item;
    while (std::getline(ss, item, kDelimiter)) {
        if (!item.empty()) {
            entries.push_back(item);
        }
    }
    return entries;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& text) {
    if (text.empty()) {
        return std::wstring();
    }
    const int needed = ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (needed <= 0) {
        throw std::runtime_error("Failed to convert UTF-8 command argument to UTF-16");
    }
    std::wstring out(static_cast<std::size_t>(needed), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), needed);
    return out;
}

std::wstring quote_win32_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring quoted = L"\"";
    for (auto it = arg.begin();; ++it) {
        unsigned backslashes = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            quoted.append(backslashes * 2, L'\\');
            break;
        }
        if (*it == L'"') {
            quoted.append(backslashes * 2 + 1, L'\\');
            quoted.push_back(L'"');
        } else {
            quoted.append(backslashes, L'\\');
            quoted.push_back(*it);
        }
    }
    quoted.push_back(L'"');
    return quoted;
}
#endif

bool json_array_contains(const nlohmann::json& arr, const std::string& value) {
    if (!arr.is_array()) {
        return false;
    }
    for (const auto& elem : arr) {
        if (elem.is_string() && elem.get<std::string>() == value) {
            return true;
        }
    }
    return false;
}

std::string resolve_known_napkin_slug(const std::string& identifier) {
    std::string lower = identifier;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("qwen4-35b-a3b") != std::string::npos || lower == "qwen4-napkin" || lower == "user.qwen4-napkin") {
        return "qwen4-35b-a3b";
    }
    if (lower.find("qwen3.8-flash-next") != std::string::npos || lower.find("flash-next") != std::string::npos) {
        return "qwen3.8-flash-next";
    }
    if (lower.find("mistral-5-nano") != std::string::npos || lower.find("nemochonk") != std::string::npos) {
        return "mistral-5-nano";
    }
    if (lower.find("muse-glimmer-1.5") != std::string::npos || lower.find("glimmer-1.5") != std::string::npos) {
        return "muse-glimmer-1.5";
    }
    return std::string();
}

}  // namespace

namespace napkin {

const BackendSpec* spec() {
    static const BackendSpec kNapkinSpec = [] {
        BackendSpec s{};
        s.recipe = "napkin";
        s.display_name = "NAPKIN Hybrid Engine (RDNA 3.5 GPU + XDNA 2 NPU)";
        s.default_backend = "hybrid";
        return s;
    }();
    return &kNapkinSpec;
}

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) {
    return std::make_unique<NapkinServer>(ctx);
}

}  // namespace napkin

NapkinServer::NapkinServer(const BackendContext& ctx)
    : WrappedServer("NapkinServer", ctx.log_level, ctx.model_manager),
      backend_manager_(ctx.backend_manager) {}

NapkinServer::NapkinServer(const std::string& log_level,
                           ModelManager* model_manager,
                           BackendManager* backend_manager)
    : WrappedServer("NapkinServer", log_level, model_manager),
      backend_manager_(backend_manager) {}

NapkinServer::~NapkinServer() {
    try {
        unload();
    } catch (...) {
    }
}

std::string NapkinServer::resolve_napkin_executable(BackendManager* /*backend_manager*/) {
    const std::string override_exe = get_env_string("NAPKIN_EXECUTABLE");
    if (!override_exe.empty()) {
        const fs::path p(override_exe);
        if (!is_executable_file(p)) {
            throw std::runtime_error(
                "NAPKIN_EXECUTABLE is set to '" + override_exe +
                "', which does not exist or is not executable.");
        }
        return fs::absolute(p).string();
    }

#ifdef _WIN32
    const std::vector<std::string> names = {"napkin.exe", "napkin.cmd", "napkin.bat"};
#else
    const std::vector<std::string> names = {"napkin", "napkin.sh"};
#endif

    for (const std::string& dir : split_search_path(get_env_string("PATH"))) {
        for (const std::string& name : names) {
            const fs::path candidate = fs::path(dir) / name;
            if (is_executable_file(candidate)) {
                return fs::absolute(candidate).string();
            }
        }
    }

    std::vector<fs::path> fallback_locations;
#ifdef _WIN32
    const std::string local_app_data = get_env_string("LOCALAPPDATA");
    if (!local_app_data.empty()) {
        fallback_locations.push_back(fs::path(local_app_data) / "NAPKIN" / ".venv" / "Scripts" / "napkin.exe");
        fallback_locations.push_back(fs::path(local_app_data) / "NAPKIN" / "napkin.cmd");
    }
    fallback_locations.push_back(fs::path("C:\\NAPKIN\\.venv\\Scripts\\napkin.exe"));
    fallback_locations.push_back(fs::path("C:\\NAPKIN\\napkin.cmd"));
#else
    const std::string home = get_env_string("HOME");
    if (!home.empty()) {
        fallback_locations.push_back(fs::path(home) / ".local" / "bin" / "napkin");
        fallback_locations.push_back(fs::path(home) / "napkin" / ".venv" / "bin" / "napkin");
        fallback_locations.push_back(fs::path(home) / "napkin" / "napkin.sh");
        fallback_locations.push_back(fs::path(home) / "NAPKIN" / ".venv" / "bin" / "napkin");
        fallback_locations.push_back(fs::path(home) / "NAPKIN" / "napkin.sh");
    }
    fallback_locations.push_back(fs::path("/opt/napkin/.venv/bin/napkin"));
    fallback_locations.push_back(fs::path("/opt/napkin/napkin.sh"));
#endif

    for (const fs::path& candidate : fallback_locations) {
        if (is_executable_file(candidate)) {
            return fs::absolute(candidate).string();
        }
    }

    throw std::runtime_error(
        "NAPKIN executable ('napkin') was not found in PATH. Install NAPKIN from "
        "https://github.com/mavizao/napkin and add its folder to PATH (or set NAPKIN_EXECUTABLE).");
}

std::vector<std::string> NapkinServer::parse_extra_napkin_args(const std::string& raw_args) {
    std::vector<std::string> tokens;
    std::string current;
    bool in_token = false;
    char quote_char = '\0';

    for (std::size_t i = 0; i < raw_args.size(); ++i) {
        const char ch = raw_args[i];
        if (quote_char != '\0') {
            if (ch == '\\' && quote_char == '"' && i + 1 < raw_args.size()) {
                current.push_back(raw_args[++i]);
            } else if (ch == quote_char) {
                quote_char = '\0';
            } else {
                current.push_back(ch);
            }
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote_char = ch;
            in_token = true;
            continue;
        }
        if (ch == '\\' && i + 1 < raw_args.size()) {
            current.push_back(raw_args[++i]);
            in_token = true;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (in_token) {
                tokens.push_back(std::move(current));
                current.clear();
                in_token = false;
            }
            continue;
        }
        current.push_back(ch);
        in_token = true;
    }

    if (quote_char != '\0') {
        throw std::runtime_error("Unclosed quote in RecipeOptions 'napkin_args': " + raw_args);
    }
    if (in_token) {
        tokens.push_back(std::move(current));
    }

    static const std::unordered_set<std::string> kReservedFlags = {
        "--host",
        "--port",
        "--model",
        "--engine-config",
        "--simulated",
        "--dry-run",
    };

    for (const std::string& tok : tokens) {
        const std::size_t eq = tok.find('=');
        const std::string flag = (eq == std::string::npos) ? tok : tok.substr(0, eq);
        if (kReservedFlags.count(flag) > 0) {
            throw std::runtime_error(
                "Flag '" + flag + "' in 'napkin_args' is managed directly by Lemonade's NapkinServer.");
        }
    }

    return tokens;
}

NapkinServer::SubprocessResult NapkinServer::run_command_capture(
    const std::string& program,
    const std::vector<std::string>& args) {
    SubprocessResult result;
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;

    HANDLE out_read = nullptr;
    HANDLE out_write = nullptr;
    HANDLE err_read = nullptr;
    HANDLE err_write = nullptr;
    if (!::CreatePipe(&out_read, &out_write, &sa, 0) ||
        !::SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0)) {
        throw std::runtime_error("Failed to create stdout pipe for NAPKIN subprocess");
    }
    if (!::CreatePipe(&err_read, &err_write, &sa, 0) ||
        !::SetHandleInformation(err_read, HANDLE_FLAG_INHERIT, 0)) {
        ::CloseHandle(out_read);
        ::CloseHandle(out_write);
        throw std::runtime_error("Failed to create stderr pipe for NAPKIN subprocess");
    }

    std::wstring cmdline;
    const std::string lower_prog = [&] {
        std::string s = program;
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return s;
    }();
    if (lower_prog.size() >= 4 &&
        (lower_prog.substr(lower_prog.size() - 4) == ".cmd" ||
         lower_prog.substr(lower_prog.size() - 4) == ".bat")) {
        cmdline = L"cmd.exe /d /s /c \"";
        cmdline += quote_win32_arg(utf8_to_wide(program));
        for (const std::string& a : args) {
            cmdline.push_back(L' ');
            cmdline += quote_win32_arg(utf8_to_wide(a));
        }
        cmdline.push_back(L'"');
    } else {
        cmdline = quote_win32_arg(utf8_to_wide(program));
        for (const std::string& a : args) {
            cmdline.push_back(L' ');
            cmdline += quote_win32_arg(utf8_to_wide(a));
        }
    }

    STARTUPINFOW si{};
    si.cb = sizeof(STARTUPINFOW);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = INVALID_HANDLE_VALUE;
    si.hStdOutput = out_write;
    si.hStdError = err_write;

    PROCESS_INFORMATION pi{};
    const BOOL ok = ::CreateProcessW(
        nullptr,
        cmdline.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        nullptr,
        &si,
        &pi);
    ::CloseHandle(out_write);
    ::CloseHandle(err_write);

    if (!ok) {
        ::CloseHandle(out_read);
        ::CloseHandle(err_read);
        throw std::runtime_error("Failed to spawn NAPKIN command: " + program);
    }

    auto drain_handle = [](HANDLE h) {
        std::string buf;
        std::array<char, 4096> chunk{};
        DWORD bytes_read = 0;
        while (::ReadFile(h, chunk.data(), static_cast<DWORD>(chunk.size()), &bytes_read, nullptr) &&
               bytes_read > 0) {
            buf.append(chunk.data(), bytes_read);
        }
        return buf;
    };

    result.stdout_text = drain_handle(out_read);
    result.stderr_text = drain_handle(err_read);
    ::CloseHandle(out_read);
    ::CloseHandle(err_read);

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    ::GetExitCodeProcess(pi.hProcess, &code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    result.exit_code = static_cast<int>(code);
#else
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (::pipe(out_pipe) != 0) {
        throw std::runtime_error("Failed to create stdout pipe for NAPKIN subprocess");
    }
    if (::pipe(err_pipe) != 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        throw std::runtime_error("Failed to create stderr pipe for NAPKIN subprocess");
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        throw std::runtime_error("fork() failed while spawning NAPKIN subprocess");
    }
    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(program.c_str()));
        for (const std::string& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        ::execv(program.c_str(), argv.data());
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    auto drain_fd = [](int fd) {
        std::string buf;
        std::array<char, 4096> chunk{};
        ssize_t n = 0;
        while ((n = ::read(fd, chunk.data(), chunk.size())) > 0) {
            buf.append(chunk.data(), static_cast<std::size_t>(n));
        }
        return buf;
    };

    result.stdout_text = drain_fd(out_pipe[0]);
    result.stderr_text = drain_fd(err_pipe[0]);
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int status = 0;
    if (::waitpid(pid, &status, 0) >= 0) {
        if (WIFEXITED(status)) {
            result.exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            result.exit_code = 128 + WTERMSIG(status);
        }
    }
#endif
    return result;
}

nlohmann::json NapkinServer::verify_machine_readiness(const std::string& napkin_exe,
                                                      const std::string& target_model) const {
    const SubprocessResult check = run_command_capture(napkin_exe, {"doctor", "--json"});
    nlohmann::json report;
    try {
        report = nlohmann::json::parse(check.stdout_text);
    } catch (const std::exception& err) {
        throw std::runtime_error(
            "Failed to parse 'napkin doctor --json' output (" + std::string(err.what()) +
            "). stderr: " + check.stderr_text);
    }

    const bool unified_ok = report.value("unified_memory_ok", false);
    const double uma_gib = report.value("uma_gib", 0.0);
    const std::string remediation = report.value("remediation", std::string());

    if (!unified_ok) {
        std::ostringstream msg;
        msg << "NAPKIN backend requires Unified Host Memory Mode (2 GB <= UMA <= 4 GB + 90% WDDM/GTT host pool), "
            << "but current UMA carveout is " << uma_gib << " GiB.";
        if (!remediation.empty()) {
            msg << " " << remediation;
        }
        throw std::runtime_error(msg.str());
    }

    if (!report.value("rocm_ok", false)) {
        throw std::runtime_error(
            "NAPKIN GPU/ROCm check failed while preparing '" + target_model + "'. " + remediation);
    }

    return report;
}

void NapkinServer::install(const std::string& /*backend*/) {
    napkin_executable_ = resolve_napkin_executable(backend_manager_);
    (void)verify_machine_readiness(napkin_executable_, "napkin");
}

std::string NapkinServer::download_model(const std::string& checkpoint,
                                         const std::string& /*mmproj*/,
                                         bool do_not_upgrade) {
    if (do_not_upgrade) {
        return checkpoint;
    }
    const std::string exe = napkin_executable_.empty()
                                ? resolve_napkin_executable(backend_manager_)
                                : napkin_executable_;
    napkin_executable_ = exe;

    // `napkin serve <checkpoint> --lemonade --auto-pull` also handles on-demand pulls,
    // while `lemonade pull` triggers this method ahead of load().
    const SubprocessResult pull_res = run_command_capture(
        exe, {"serve", checkpoint, "--lemonade", "--auto-pull", "--dry-run"});
    if (pull_res.exit_code != 0) {
        // Fallback to explicit `napkin pull --yes` when weights are not yet on disk.
        const std::string resolved_slug = resolve_known_napkin_slug(checkpoint);
        const std::string model_arg = resolved_slug.empty() ? checkpoint : resolved_slug;
        const SubprocessResult dl = run_command_capture(exe, {"pull", model_arg, "--yes"});
        if (dl.exit_code != 0 && dl.exit_code != 1) {
            throw std::runtime_error(
                "NAPKIN failed to pull '" + model_arg + "' (exit " +
                std::to_string(dl.exit_code) + "): " + dl.stderr_text + " " + dl.stdout_text);
        }
    }
    return checkpoint;
}

void NapkinServer::load(const std::string& model_name,
                        const ModelInfo& model_info,
                        const RecipeOptions& options,
                        bool do_not_upgrade) {
    napkin_executable_ = resolve_napkin_executable(backend_manager_);
    const std::string target_model = !model_name.empty() ? model_name : model_info.checkpoint();
    if (target_model.empty()) {
        throw std::runtime_error("NapkinServer::load called with empty model_name and checkpoint.");
    }

    const nlohmann::json readiness = verify_machine_readiness(napkin_executable_, target_model);
    const std::string raw_extra_args = options.get_string("napkin_args", "");
    const std::vector<std::string> extra_args = parse_extra_napkin_args(raw_extra_args);

    const bool requested_no_npu =
        std::find(extra_args.begin(), extra_args.end(), "--no-npu") != extra_args.end();

    port_ = choose_port();

    ServerCommand command;
    command.program = napkin_executable_;
    command.args = {
        "serve",
        target_model,
        "--lemonade",
        "--host",
        kLoopbackHost,
        "--port",
        std::to_string(port_),
    };

    if (!do_not_upgrade) {
        command.args.push_back("--auto-pull");
    } else if (readiness.contains("models_ready") && readiness["models_ready"].is_array()) {
        const std::string expected_slug = resolve_known_napkin_slug(target_model);
        const bool ready = expected_slug.empty()
                               ? !readiness["models_ready"].empty()
                               : json_array_contains(readiness["models_ready"], expected_slug);
        if (!ready) {
            const std::string hint_slug = expected_slug.empty() ? target_model : expected_slug;
            throw std::runtime_error(
                "NAPKIN model '" + target_model + "' is not ready on disk and do_not_upgrade=true. "
                "Run 'napkin pull " + hint_slug + "' first.");
        }
    }

    const int ctx_size = options.get_int("ctx_size", 0);
    if (ctx_size > 0) {
        command.args.push_back("--context");
        command.args.push_back(std::to_string(ctx_size));
    }

    if (!readiness.value("npu_ok", false) && !requested_no_npu) {
        command.args.push_back("--no-npu");
    }

    for (const std::string& arg : extra_args) {
        command.args.push_back(arg);
    }

    command.port = port_;
    command.ready_endpoint = "/health";

    loaded_model_target_ = target_model;
    start_server(std::make_unique<NativeProcess>(ProcessOutput{is_debug(), false}), command);
}

void NapkinServer::unload() {
    WrappedServer::unload();
    loaded_model_target_.clear();

    // Safety net: on Windows, TerminateProcess may terminate the Python HTTP wrapper before
    // its finally block finishes; `napkin resident --stop` is idempotent and ensures 100%
    // of unified GPU/RAM weights and XDNA 2 NPU contexts are released immediately.
    if (!napkin_executable_.empty()) {
        try {
            (void)run_command_capture(napkin_executable_, {"resident", "--stop"});
        } catch (...) {
        }
    }
}

nlohmann::json NapkinServer::forward_json_post(const std::string& endpoint_path,
                                               const nlohmann::json& payload) const {
    if (port_ <= 0) {
        throw std::runtime_error("NapkinServer is not loaded; cannot forward POST " + endpoint_path);
    }
    httplib::Client client(kLoopbackHost, port_);
    client.set_connection_timeout(kConnectTimeoutSeconds, 0);
    client.set_read_timeout(kInferenceReadTimeoutSeconds, 0);
    client.set_write_timeout(kInferenceReadTimeoutSeconds, 0);

    const auto res = client.Post(endpoint_path, payload.dump(), "application/json");
    if (!res) {
        throw std::runtime_error(
            "HTTP connection to NAPKIN server failed on POST " + endpoint_path +
            " (error " + httplib::to_string(res.error()) + ")");
    }
    nlohmann::json parsed = nlohmann::json::parse(res->body, nullptr, false);
    if (res->status >= 400) {
        if (!parsed.is_discarded() && parsed.is_object()) {
            parsed["http_status"] = res->status;
            return parsed;
        }
        throw std::runtime_error(
            "NAPKIN server returned HTTP " + std::to_string(res->status) +
            " on POST " + endpoint_path + ": " + res->body);
    }
    if (parsed.is_discarded()) {
        throw std::runtime_error("Invalid JSON response from NAPKIN server on POST " + endpoint_path);
    }
    return parsed;
}

nlohmann::json NapkinServer::forward_json_get(const std::string& endpoint_path) const {
    if (port_ <= 0) {
        throw std::runtime_error("NapkinServer is not loaded; cannot forward GET " + endpoint_path);
    }
    httplib::Client client(kLoopbackHost, port_);
    client.set_connection_timeout(kConnectTimeoutSeconds, 0);
    client.set_read_timeout(30, 0);

    const auto res = client.Get(endpoint_path);
    if (!res) {
        throw std::runtime_error(
            "HTTP connection to NAPKIN server failed on GET " + endpoint_path +
            " (error " + httplib::to_string(res.error()) + ")");
    }
    nlohmann::json parsed = nlohmann::json::parse(res->body, nullptr, false);
    if (res->status >= 400 || parsed.is_discarded()) {
        throw std::runtime_error(
            "NAPKIN server returned HTTP " + std::to_string(res->status) +
            " on GET " + endpoint_path + ": " + res->body);
    }
    return parsed;
}

void NapkinServer::forward_streaming_post(const std::string& endpoint_path,
                                          const std::string& request_body,
                                          httplib::DataSink& sink) {
    if (port_ <= 0) {
        throw std::runtime_error("NapkinServer is not loaded; cannot stream POST " + endpoint_path);
    }
    httplib::Client client(kLoopbackHost, port_);
    client.set_connection_timeout(kConnectTimeoutSeconds, 0);
    client.set_read_timeout(kInferenceReadTimeoutSeconds, 0);
    client.set_write_timeout(kInferenceReadTimeoutSeconds, 0);

    httplib::Request req;
    req.method = "POST";
    req.path = endpoint_path;
    req.headers.emplace("Content-Type", "application/json");
    req.headers.emplace("Accept", "text/event-stream");
    req.body = request_body;
    req.content_receiver = [&sink](const char* data,
                                   std::size_t data_length,
                                   std::uint64_t /*offset*/,
                                   std::uint64_t /*total_length*/) -> bool {
        return sink.write(data, data_length);
    };

    httplib::Response res;
    httplib::Error err = httplib::Error::Success;
    if (!client.send(req, res, err)) {
        throw std::runtime_error(
            "Streaming proxy to NAPKIN failed on " + endpoint_path +
            " (error " + httplib::to_string(err) + ")");
    }
    sink.done();
}

nlohmann::json NapkinServer::chat_completion(const nlohmann::json& request) {
    return forward_json_post("/v1/chat/completions", request);
}

nlohmann::json NapkinServer::completion(const nlohmann::json& request) {
    return forward_json_post("/v1/completions", request);
}

nlohmann::json NapkinServer::responses(const nlohmann::json& request) {
    return forward_json_post("/v1/responses", request);
}

nlohmann::json NapkinServer::list_models() {
    return forward_json_get("/v1/models");
}

nlohmann::json NapkinServer::health() {
    return forward_json_get("/health");
}

}  // namespace backends
}  // namespace lemon
