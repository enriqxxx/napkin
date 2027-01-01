#!/usr/bin/env bash
# Instalador Linux/WSL do ambiente NAPKIN (ROCm, NPU XDNA 2 via amdxdna e Modo de Memória Unificado, sem PyTorch).
#
# Responsabilidades:
# - conferir Linux e Python 3.12+ (`python3` + módulo `venv`);
# - opcionalmente configurar os limites do kernel Linux para o Modo de Memória Unificado (`--configure-unified-memory`,
#   gravando `/etc/modprobe.d/99-napkin-unified-memory.conf` com `amdgpu gttsize` e `ttm pages_limit` em 90% da RAM,
#   `/etc/security/limits.d/99-napkin-memlock.conf` com `memlock unlimited` para `*` e `root`, e
#   `/etc/udev/rules.d/99-napkin-fclk.rules` permitindo ao grupo `render`/`video` fixar/restaurar `pp_dpm_fclk` sem `sudo`,
#   além de atualizar o initramfs);
# - criar `.venv` na raiz do repositório, instalar `requirements.txt` e o próprio NAPKIN em modo editável
#   (`--no-deps --editable`), disponibilizando `.venv/bin/napkin` e `./napkin.sh`;
# - opcionalmente instalar as wheels do ROCm (`--install-rocm-wheel`) quando `/opt/rocm` ou `$ROCM_PATH` não estiverem
#   presentes;
# - executar `napkin doctor` ao final (incluindo o portão do Modo de Memória Unificado) e exibir os próximos passos.
#
# @package napkin.installer
# @llmdoc Sem `--configure-unified-memory`, não altera arquivos do sistema nem exige `sudo`. Funciona tanto em Linux
#         bare-metal (`/dev/kfd` + `/opt/rocm`) quanto em WSL2 (`/dev/dxg` + ROCm SDK). Mensagens ao usuário em inglês;
#         identificadores internos em pt-BR.

set -euo pipefail

raiz="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
instalar_wheel_rocm=0
configurar_memoria_unificada=0

parar() {
  # Encerra a instalação com mensagem descritiva em stderr.
  # @param $1 Motivo da falha.
  printf 'NAPKIN installer: %s\n' "$1" >&2
  exit 1
}

configurar_linux_memoria_unificada() {
  # Grava /etc/modprobe.d/99-napkin-unified-memory.conf e /etc/security/limits.d/99-napkin-memlock.conf (Linux nativo).
  if [[ -e /dev/dxg && ! -e /dev/kfd ]]; then
    parar "--configure-unified-memory is for native bare-metal Linux (/dev/kfd). On WSL2/Windows 11, import installer\\windows-unified-memory.reg on Windows and reboot."
  fi
  local ram_blocos_bytes=0
  if [[ -r /sys/devices/system/memory/block_size_bytes ]]; then
    local tam_bloco_hex
    tam_bloco_hex="$(cat /sys/devices/system/memory/block_size_bytes)"
    local n_blocos=0
    local b
    for b in /sys/devices/system/memory/memory[0-9]*; do
      [[ -d "$b" ]] && n_blocos=$((n_blocos + 1))
    done
    ram_blocos_bytes=$(( n_blocos * (16#$tam_bloco_hex) ))
  fi
  local vram_uma_bytes=0
  local prefixos_apu_kfd=()
  local arq_prop
  for arq_prop in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [[ -r "$arq_prop" ]] || continue
    local gfx_ver="" dom=0 loc=""
    gfx_ver="$(awk '$1=="gfx_target_version" {print $2; exit}' "$arq_prop")"
    case "$gfx_ver" in
      110500|110501|110502)
        dom="$(awk '$1=="domain" {print $2; exit}' "$arq_prop")"
        loc="$(awk '$1=="location_id" {print $2; exit}' "$arq_prop")"
        if [[ "$dom" =~ ^[0-9]+$ && "$loc" =~ ^[0-9]+$ ]]; then
          prefixos_apu_kfd+=("$(printf '%04x:%02x:%02x.' "$(( dom & 0xffff ))" "$(( (loc >> 8) & 0xff ))" "$(( (loc >> 3) & 0x1f ))")")
        fi
        ;;
    esac
  done

  local cartoes_amd_dirs=()
  local cartoes_amd_slots=()
  local arq_vram
  for arq_vram in /sys/class/drm/card*/device/mem_info_vram_total; do
    [[ -r "$arq_vram" ]] || continue
    local dir_dev nome_cartao
    dir_dev="$(dirname "$arq_vram")"
    nome_cartao="$(basename "$(dirname "$dir_dev")")"
    [[ "$nome_cartao" == *-* ]] && continue
    if [[ -r "$dir_dev/vendor" ]] && [[ "$(tr '[:upper:]' '[:lower:]' < "$dir_dev/vendor" | tr -d '[:space:]')" == "0x1002" ]]; then
      local slot_pci=""
      if [[ -r "$dir_dev/uevent" ]]; then
        slot_pci="$(awk -F= '$1=="PCI_SLOT_NAME" {print tolower($2); exit}' "$dir_dev/uevent" | tr -d '[:space:]')"
      fi
      cartoes_amd_dirs+=("$dir_dev")
      cartoes_amd_slots+=("$slot_pci")
    fi
  done

  local dir_apu_escolhido=""
  if (( ${#prefixos_apu_kfd[@]} > 0 )); then
    local idx_c pref_apu
    for idx_c in "${!cartoes_amd_dirs[@]}"; do
      for pref_apu in "${prefixos_apu_kfd[@]}"; do
        if [[ "${cartoes_amd_slots[$idx_c]}" == "${pref_apu}"* ]]; then
          dir_apu_escolhido="${cartoes_amd_dirs[$idx_c]}"
          break 2
        fi
      done
    done
  elif (( ${#cartoes_amd_dirs[@]} == 1 )); then
    dir_apu_escolhido="${cartoes_amd_dirs[0]}"
  fi

  if [[ -n "$dir_apu_escolhido" && -r "$dir_apu_escolhido/mem_info_vram_total" ]]; then
    vram_uma_bytes="$(tr -d '[:space:]' < "$dir_apu_escolhido/mem_info_vram_total")"
    [[ "$vram_uma_bytes" =~ ^[0-9]+$ ]] || vram_uma_bytes=0
  fi
  local ram_visivel_mib=0
  if (( ram_blocos_bytes > 0 )); then
    # Os blocos em /sys/devices/system/memory ja excluem o carveout UMA da BIOS:
    # somamos o UMA atual para obter a RAM fisica total e descontamos uma unica vez o UMA alvo (atual se 2..4 GB, senao 2048 MiB),
    # reproduzindo ao inteiro a conta de napkin.memoria_unificada.parametros_gtt_unificado_linux.
    local ram_total_mib=$(( (ram_blocos_bytes + vram_uma_bytes) / (1024 * 1024) ))
    local vram_uma_mib=$(( vram_uma_bytes / (1024 * 1024) ))
    local uma_base_mib=2048
    if (( vram_uma_mib >= 1536 && vram_uma_mib <= 4608 )); then
      uma_base_mib=$vram_uma_mib
    fi
    ram_visivel_mib=$(( ram_total_mib - uma_base_mib ))
  else
    local mem_kb
    mem_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
    ram_visivel_mib=$(( mem_kb / 1024 ))
  fi
  if (( ram_visivel_mib < 8192 )); then
    ram_visivel_mib=8192
  fi
  local gtt_mib=$(( ram_visivel_mib * 90 / 100 ))
  if (( gtt_mib < 8192 )); then
    gtt_mib=8192
  fi
  local pages_lim=$(( gtt_mib * 256 ))

  local prefixo_sudo=()
  if (( EUID != 0 )); then
    command -v sudo >/dev/null 2>&1 || parar "run as root or install sudo to use --configure-unified-memory."
    prefixo_sudo=(sudo)
  fi

  printf 'Writing /etc/modprobe.d/99-napkin-unified-memory.conf (gttsize=%d MiB, pages_limit=%d) ...\n' "$gtt_mib" "$pages_lim"
  "${prefixo_sudo[@]}" mkdir -p /etc/modprobe.d /etc/security/limits.d /etc/udev/rules.d
  printf '# NAPKIN Unified Host Memory Mode (90%% of system RAM exposed to amdgpu GTT/TTM)\noptions amdgpu gttsize=%d\noptions ttm pages_limit=%d page_pool_size=%d\n' \
    "$gtt_mib" "$pages_lim" "$pages_lim" | "${prefixo_sudo[@]}" tee /etc/modprobe.d/99-napkin-unified-memory.conf >/dev/null
  printf '# NAPKIN Unified Host Memory Mode (allow ROCm/amdxdna host page pinning, including root)\n* soft memlock unlimited\n* hard memlock unlimited\nroot soft memlock unlimited\nroot hard memlock unlimited\n' \
    | "${prefixo_sudo[@]}" tee /etc/security/limits.d/99-napkin-memlock.conf >/dev/null

  local grupo_gpu="render"
  if command -v getent >/dev/null 2>&1 && ! getent group render >/dev/null 2>&1 && getent group video >/dev/null 2>&1; then
    grupo_gpu="video"
  fi
  printf '# NAPKIN Strix Halo XDNA 2 NPU safety: allow %s group to pin/restore Data Fabric FCLK without sudo\nSUBSYSTEM=="drm", KERNEL=="card[0-9]*", ATTRS{vendor}=="0x1002", RUN+="/bin/sh -c '\''chgrp %s /sys$devpath/device/power_dpm_force_performance_level /sys$devpath/device/pp_dpm_fclk 2>/dev/null && chmod 0664 /sys$devpath/device/power_dpm_force_performance_level /sys$devpath/device/pp_dpm_fclk 2>/dev/null || true'\''"\n' \
    "$grupo_gpu" "$grupo_gpu" | "${prefixo_sudo[@]}" tee /etc/udev/rules.d/99-napkin-fclk.rules >/dev/null
  if [[ -n "$dir_apu_escolhido" ]]; then
    "${prefixo_sudo[@]}" chgrp "$grupo_gpu" "$dir_apu_escolhido/power_dpm_force_performance_level" "$dir_apu_escolhido/pp_dpm_fclk" 2>/dev/null || true
    "${prefixo_sudo[@]}" chmod 0664 "$dir_apu_escolhido/power_dpm_force_performance_level" "$dir_apu_escolhido/pp_dpm_fclk" 2>/dev/null || true
  fi
  if command -v udevadm >/dev/null 2>&1; then
    "${prefixo_sudo[@]}" udevadm control --reload-rules 2>/dev/null || true
    "${prefixo_sudo[@]}" udevadm trigger --subsystem-match=drm 2>/dev/null || true
  fi

  if command -v update-initramfs >/dev/null 2>&1; then
    printf 'Updating initramfs so early-KMS amdgpu loads the new GTT limit on next boot ...\n'
    "${prefixo_sudo[@]}" update-initramfs -u
  elif command -v dracut >/dev/null 2>&1; then
    printf 'Updating initramfs via dracut so early-KMS amdgpu loads the new GTT limit on next boot ...\n'
    "${prefixo_sudo[@]}" dracut --force
  fi
  printf 'Linux Unified Host Memory limits written. Set BIOS UMA Frame Buffer Size to 2 GB (between 2 GB and 4 GB) and reboot.\n'
}

while (( $# > 0 )); do
  case "$1" in
    --root)
      (( $# >= 2 )) || parar "--root requires a directory path."
      raiz="$2"
      shift 2
      ;;
    --install-rocm-wheel)
      instalar_wheel_rocm=1
      shift
      ;;
    --configure-unified-memory)
      configurar_memoria_unificada=1
      shift
      ;;
    -h|--help)
      printf 'Usage: %s [--root <repo-dir>] [--install-rocm-wheel] [--configure-unified-memory]\n' "$0"
      exit 0
      ;;
    *)
      parar "unknown argument: $1"
      ;;
  esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
  parar "this installer targets Linux / WSL2 (found $(uname -s)). On Windows 11 use installer\\install.ps1."
fi

if ! command -v python3 >/dev/null 2>&1; then
  parar "python3 (>= 3.12) not found. Install Python 3.12+ and python3-venv first."
fi

if ! python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"; then
  ver="$(python3 -c 'import sys; print(sys.version.split()[0])')"
  parar "Python 3.12+ is required (found $ver)."
fi

if (( configurar_memoria_unificada == 1 )); then
  configurar_linux_memoria_unificada
fi

prefixo_usuario=()
if (( EUID == 0 )) && [[ -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]] && command -v sudo >/dev/null 2>&1; then
  prefixo_usuario=(sudo -u "$SUDO_USER" -H)
fi

ambiente="$raiz/.venv"
if [[ ! -d "$ambiente" ]]; then
  printf 'Creating %s\n' "$ambiente"
  "${prefixo_usuario[@]}" python3 -m venv "$ambiente" || parar "could not create $ambiente (install python3-venv if missing)."
fi

py="$ambiente/bin/python"
printf 'Installing Python dependencies\n'
"${prefixo_usuario[@]}" "$py" -m pip install --upgrade pip || parar "pip upgrade failed."
"${prefixo_usuario[@]}" "$py" -m pip install -r "$raiz/requirements.txt" || parar "pip install of requirements.txt failed."

printf 'Installing NAPKIN into the environment (editable)\n'
"${prefixo_usuario[@]}" "$py" -m pip install --no-deps --editable "$raiz" || parar "pip install of NAPKIN failed."

if (( instalar_wheel_rocm == 1 )); then
  "${prefixo_usuario[@]}" "$py" -m napkin.rocm install || parar "ROCm wheel install failed."
fi

chmod +x "$raiz/napkin.sh" "$raiz/claude-wrapper.sh" "$raiz/installer/install.sh" 2>/dev/null || true

printf 'Checking this machine\n'
set +e
if (( configurar_memoria_unificada == 1 )); then
  "${prefixo_usuario[@]}" env NAPKIN_ALLOW_PENDING_UNIFIED_MEMORY=1 "$py" -m napkin doctor
else
  "${prefixo_usuario[@]}" "$py" -m napkin doctor
fi
codigo_doctor=$?
set -e

if (( codigo_doctor != 0 )); then
  printf 'Fix the failed checks above (e.g. ./installer/install.sh --configure-unified-memory + BIOS UMA <= 4 GB + reboot) before running inference.\n' >&2
  exit "$codigo_doctor"
fi
if (( configurar_memoria_unificada == 1 )); then
  printf '\nUnified Host Memory kernel limits are written (/etc/modprobe.d/99-napkin-unified-memory.conf, /etc/security/limits.d/99-napkin-memlock.conf, /etc/udev/rules.d/99-napkin-fclk.rules).\n'
  printf 'If you have not rebooted since configuring Unified Host Memory Mode, set BIOS UMA Frame Buffer Size to 2 GB (2..4 GB) and reboot Linux once before loading models, then verify with: ./napkin.sh doctor\n'
fi
printf '\nInstallation done. Next steps from %s:\n' "$raiz"
printf '  ./napkin.sh pull                       # menu: downloads the weights and the prebuilt engine\n'
printf '  ./napkin.sh resident --fast --model <model id>\n'
printf '  ./napkin.sh serve --model <model id>\n'
printf 'After a git pull, run this installer again: a new version may need new Python packages.\n'
printf 'To compile the engine yourself, run ./napkin.sh build <model id> after the pull.\n'
exit "$codigo_doctor"
