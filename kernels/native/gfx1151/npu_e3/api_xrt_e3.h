/**
 * A API do XRT usada pelo prefill E3: a do SDK no Windows, a de xrt_linux.h (driver do kernel) no Linux.
 * @package megakernel.gfx1151.NPU.E3
 */
#pragma once
#if defined(_WIN32)
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#else
#include "xrt_linux.h"
#endif
