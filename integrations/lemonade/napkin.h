#pragma once

#include "lemon/backends/backend_descriptor.h"

#include <set>
#include <string>

namespace lemon {
namespace backends {
namespace napkin {

// Arguments napkin_args must not carry: they would move the listener off the port
// Lemonade proxies to, swap the model behind the router, or keep the weights loaded
// after an unload.
inline const std::set<std::string>& reserved_custom_arg_flags() {
    static const std::set<std::string> flags = {
        "--allow-external",
        "--allow-no-token",
        "--context",
        "--dry-run",
        "--engine-config",
        "--host",
        "--lemonade",
        "--model",
        "--port",
        "--simulated",
        "--token-file",
    };
    return flags;
}

inline const BackendDescriptor descriptor = {
    /*recipe*/          "napkin",
    /*display_name*/    "NAPKIN",
#ifdef _WIN32
    /*binary*/          "napkin.exe",
#else
    /*binary*/          "napkin",
#endif
    /*config_section*/  "",  // defaults to recipe
    /*default_device*/  DEVICE_GPU | DEVICE_NPU,
    // NAPKIN divides the whole unified memory and holds the NPU, so no other local
    // model fits beside it.
    /*slot_policy*/     SlotPolicy::ExclusiveHost,
    /*selectable_backend*/ false,  // system is the only backend
    /*uses_ctx_size*/   true,
    /*dynamic_models*/  false,
    /*options*/ {
        {"napkin_args", "--napkin-args", "", "ARGS",
         "Custom arguments to pass to napkin serve", "NAPKIN Options"},
    },
    /*support*/ {
        {"system", BackendTier::Guest, BackendFormat::Native, {"windows", "linux"},
         {{"amd_gpu", {"gfx1150", "gfx1151", "gfx1152"}}},
         "AMD Ryzen AI 300 and Ryzen AI Max (GPU + XDNA2 NPU)"},
    },
    /*about*/ {
        {"system", {"Runs the GPU and the NPU of Ryzen AI APUs on the same prompt, with kernels written for each "
                    "model it supports.",
                    "NAPKIN (mavizao)", "Your system", "Apache-2.0", "https://github.com/mavizao/NAPKIN"}},
    },
    /*supported_modes*/ {"chat"},
    /*required_checkpoints*/ {"main"},
    /*optional_checkpoints*/ {},
    /*default_capabilities*/ {},
    /*web_display_name*/ "NAPKIN",
    /*rocm_channels*/   {},
    /*exposes_prometheus_metrics*/ false,
    /*rocm_requires_cwsr_fix*/ false,
    /*version_policy*/  VersionPolicy::Exact,
    /*self_manages_downloads*/ true,  // napkin pull also converts the weights and installs the engine
    /*takes_args*/      true,
    /*arg_variants*/    {},
    /*bin_variants*/    {},
    /*config_extra*/    {{"prefer_system", true}},
    // Flash Next reads its n-gram table from disk, so what must fit in the GPU's
    // pool is each model's min_resident_gb, not the size of its weights.
    /*streams_model_from_storage*/ true,
};

}  // namespace napkin
}  // namespace backends
}  // namespace lemon
