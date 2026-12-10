#!/bin/bash
# SPDX-FileCopyrightText: 2026 Malte Dreyer
# SPDX-License-Identifier: MIT
# =============================================================================
# LLM Manager - install script
# =============================================================================
# Checks and installs every prerequisite on Linux systems.
#
# Supported distributions:
#   - Ubuntu 20.04+ / Debian 11+
#   - RHEL 8+ / Rocky Linux 8+ / AlmaLinux 8+
#   - Fedora 38+
#   - openSUSE Leap 15.4+
#   - WSL2 (Windows Subsystem for Linux)
#
# Usage:
#   sudo bash install.sh          # full installation
#   sudo bash install.sh --check  # check only, install nothing
#   sudo bash install.sh --help   # show help
#
# NOTE: always invoke it as "bash install.sh", NOT ". ./install.sh"
#
# =============================================================================

# --- Bash guard: in case it was invoked with sh/ash/dash by mistake ---
if [ -z "${BASH_VERSION:-}" ]; then
    echo "ERROR: this script requires bash."
    echo ""
    echo "Please start it with:"
    echo "  sudo bash install.sh"
    echo ""
    echo "(NOT: sh install.sh, . ./install.sh, or source install.sh)"
    exit 1
fi

set -euo pipefail

# === Configuration ===
# The service and directory name default to the project name. Both can be
# overridden through the environment, e.g.
#   SERVICE_NAME=my-manager sudo -E bash install.sh
#
# If the default directory does not exist but another /opt/<name> already holds
# an installation (manager.py plus config.json), that one is adopted instead of
# creating a second service alongside it. An explicit SERVICE_NAME always wins.
DEFAULT_SERVICE_NAME="gpu-llm-manager"

if [[ -z "${SERVICE_NAME:-}" ]]; then
    SERVICE_NAME="${DEFAULT_SERVICE_NAME}"
    if [[ ! -d "/opt/${DEFAULT_SERVICE_NAME}" ]]; then
        for _candidate in /opt/*/; do
            [[ -f "${_candidate}manager.py" && -f "${_candidate}config.json" ]] || continue
            _candidate="${_candidate%/}"
            SERVICE_NAME="$(basename "${_candidate}")"
            ADOPTED_INSTALL_NAME="${SERVICE_NAME}"
            break
        done
    fi
fi

INSTALL_DIR="${INSTALL_DIR:-/opt/${SERVICE_NAME}}"
CACHE_DIR="${CACHE_DIR:-/var/lib/llm-cache}"
SERVICE_USER="${SUDO_USER:-$(whoami)}"
MANAGER_SCRIPT="manager.py"
VENV_DIR="${INSTALL_DIR}/venv"
SYSTEMD_SERVICE="${SERVICE_NAME}"
# Optional env file for secrets (HF_TOKEN and friends) - tokens do NOT belong
# in the unit file. The leading "-" in EnvironmentFile makes it optional.
SERVICE_ENV_FILE="${SERVICE_ENV_FILE:-/etc/${SERVICE_NAME}.env}"

# Colours (disabled when there is no terminal)
if [[ -t 1 ]]; then
    RED='\033[0;31m'
    GREEN='\033[0;32m'
    YELLOW='\033[1;33m'
    BLUE='\033[0;34m'
    NC='\033[0m'
else
    RED='' GREEN='' YELLOW='' BLUE='' NC=''
fi

# === Helper functions ===

info()    { echo -e "${BLUE}ℹ️  $*${NC}"; }
ok()      { echo -e "${GREEN}✅ $*${NC}"; }
warn()    { echo -e "${YELLOW}⚠️  $*${NC}"; }
fail()    { echo -e "${RED}❌ $*${NC}"; }
header()  { echo; echo -e "${BLUE}═══════════════════════════════════════════════════${NC}"; echo -e "${BLUE}  $*${NC}"; echo -e "${BLUE}═══════════════════════════════════════════════════${NC}"; }

CHECK_ONLY=false
ERRORS=0
WARNINGS=0
IS_WSL=false
HAS_SYSTEMD=false

usage() {
    echo "LLM Manager — Installer"
    echo
    echo "Usage: sudo bash install.sh [OPTIONS]"
    echo
    echo "Optionen:"
    echo "  --check     Check only, install nothing"
    echo "  --help      Diese Hilfe anzeigen"
    echo "  --cache-dir DIR   Alternative cache directory (default: ${CACHE_DIR})"
    echo "  --user USER       Service user (default: ${SERVICE_USER})"
    echo
    exit 0
}

# === Parse arguments ===
while [[ $# -gt 0 ]]; do
    case $1 in
        --check)     CHECK_ONLY=true; shift ;;
        --help)      usage ;;
        --cache-dir) CACHE_DIR="$2"; shift 2 ;;
        --user)      SERVICE_USER="$2"; shift 2 ;;
        *)           fail "Unbekannte Option: $1"; usage ;;
    esac
done

# === Root check (portable, without $EUID) ===
if [[ "$(id -u)" -ne 0 ]]; then
    fail "This script has to be run as root"
    echo ""
    echo "  sudo bash install.sh"
    echo ""
    exit 1
fi

# === WSL2 detection ===
detect_wsl() {
    if grep -qiE "(microsoft|wsl)" /proc/version 2>/dev/null; then
        IS_WSL=true
    elif [[ -n "${WSL_DISTRO_NAME:-}" ]]; then
        IS_WSL=true
    fi
}

# === Systemd detection ===
detect_systemd() {
    if command -v systemctl &>/dev/null && systemctl is-system-running &>/dev/null 2>&1; then
        HAS_SYSTEMD=true
    elif [[ -d /run/systemd/system ]]; then
        HAS_SYSTEMD=true
    fi
}

detect_wsl
detect_systemd

# WSL2: nvidia-smi lives in /usr/lib/wsl/lib/, not on root's PATH
if [[ "${IS_WSL}" == true && -d /usr/lib/wsl/lib ]]; then
    export PATH="${PATH}:/usr/lib/wsl/lib"
fi

# === Distribution detection ===
detect_distro() {
    # Set the defaults BEFORE sourcing os-release (Alpine, for instance, sets no VERSION_ID)
    DISTRO_ID="unknown"
    DISTRO_VERSION="0"
    DISTRO_NAME="Unbekannte Distribution"
    
    if [[ -f /etc/os-release ]]; then
        # Extract the variables one by one (safe against missing fields)
        DISTRO_ID="$(. /etc/os-release && echo "${ID:-unknown}")"
        DISTRO_VERSION="$(. /etc/os-release && echo "${VERSION_ID:-0}")"
        DISTRO_NAME="$(. /etc/os-release && echo "${PRETTY_NAME:-${ID:-unknown}}")"
    fi
    
    # Determine the package manager
    if command -v apt-get &>/dev/null; then
        PKG_MGR="apt"
    elif command -v apk &>/dev/null; then
        PKG_MGR="apk"
    elif command -v dnf &>/dev/null; then
        PKG_MGR="dnf"
    elif command -v zypper &>/dev/null; then
        PKG_MGR="zypper"
    else
        PKG_MGR="unknown"
    fi
}

pkg_install() {
    local packages=("$@")
    case $PKG_MGR in
        apt)    apt-get install -y "${packages[@]}" ;;
        apk)    apk add "${packages[@]}" ;;
        dnf)    dnf install -y "${packages[@]}" ;;
        zypper) zypper install -y "${packages[@]}" ;;
        *)      fail "Package manager not supported: ${PKG_MGR}"; return 1 ;;
    esac
}

pkg_update() {
    case $PKG_MGR in
        apt)    apt-get update -qq ;;
        apk)    apk update -q ;;
        dnf)    dnf makecache -q ;;
        zypper) zypper refresh -q ;;
    esac
}


# ============================================================================
# Phase 1: system check
# ============================================================================

header "Phase 1: system check"

if [[ -n "${ADOPTED_INSTALL_NAME:-}" ]]; then
    info "Existing installation '${ADOPTED_INSTALL_NAME}' found - installing into it"
    info "To use '${DEFAULT_SERVICE_NAME}' instead, run with SERVICE_NAME=${DEFAULT_SERVICE_NAME}"
fi

detect_distro
info "Distribution: ${DISTRO_NAME}"
info "Package manager: ${PKG_MGR}"
info "Service user: ${SERVICE_USER}"

# --- WSL2 info ---
if [[ "${IS_WSL}" == true ]]; then
    info "WSL2 detected - Windows Subsystem for Linux"
    if [[ "${HAS_SYSTEMD}" == true ]]; then
        ok "systemd available (WSL2 with systemd support)"
    else
        warn "No systemd - a start script will be created instead"
        warn "Enable systemd: /etc/wsl.conf -> [boot] systemd=true, then wsl --shutdown"
    fi
fi

# --- Kernel & architecture ---
KERNEL=$(uname -r)
ARCH=$(uname -m)
info "Kernel: ${KERNEL} (${ARCH})"

if [[ "${ARCH}" != "x86_64" && "${ARCH}" != "aarch64" ]]; then
    fail "Only x86_64 and aarch64 are supported (found: ${ARCH})"
    ERRORS=$((ERRORS + 1))
elif [[ "${ARCH}" == "aarch64" ]]; then
    warn "ARM64/aarch64 detected - vLLM Docker images may not be available"
    warn "vLLM officially supports x86_64 only. For ARM (Jetson/Grace) you may need to build your own image."
    WARNINGS=$((WARNINGS + 1))
fi


# ============================================================================
# Phase 2: NVIDIA driver
# ============================================================================

header "Phase 2: NVIDIA-Treiber"

if [[ "${IS_WSL}" == true ]]; then
    info "WSL2: the GPU driver is provided by the Windows host"
    info "Make sure the NVIDIA driver is installed under Windows"
fi

if command -v nvidia-smi &>/dev/null; then
    NVIDIA_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo "unbekannt")
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo "0")
    GPU_LIST=$(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || echo "error")
    
    ok "NVIDIA-Treiber: ${NVIDIA_DRIVER}"
    ok "GPUs detected: ${GPU_COUNT}"
    echo "${GPU_LIST}" | while IFS= read -r line; do
        info "   ${line}"
    done
    
    # Check the driver version (minimum 535.x for current vLLM)
    DRIVER_MAJOR=$(echo "${NVIDIA_DRIVER}" | cut -d. -f1)
    if [[ "${DRIVER_MAJOR}" -lt 535 ]]; then
        warn "Driver ${NVIDIA_DRIVER} is outdated (recommended: >=535)"
        warn "Newer vLLM versions may require a more recent driver"
        WARNINGS=$((WARNINGS + 1))
    fi
else
    fail "nvidia-smi not found - the NVIDIA driver is not installed"
    echo
    info "Installation (Ubuntu/Debian):"
    info "   sudo apt install nvidia-driver-555"
    info ""
    info "Installation (RHEL/Rocky/Alma):"
    info "   sudo dnf install nvidia-driver"
    info ""
    info "Oder: https://www.nvidia.com/Download/index.aspx"
    ERRORS=$((ERRORS + 1))
fi


# ============================================================================
# Phase 3: Docker
# ============================================================================

header "Phase 3: Docker Engine"

# WSL2: Docker Desktop or Docker CE?
if [[ "${IS_WSL}" == true ]]; then
    info "WSL2: Docker can run through Docker Desktop (Windows) or Docker CE (inside WSL)"
fi

if command -v docker &>/dev/null; then
    DOCKER_VERSION=$(docker --version 2>/dev/null || echo "unbekannt")
    ok "Docker: ${DOCKER_VERSION}"
    
    # Check the Docker daemon
    if timeout 15 docker info &>/dev/null; then
        ok "Docker daemon is running"
    else
        fail "Docker daemon is not running (or takes too long to answer)"
        if [[ "${HAS_SYSTEMD}" == true ]]; then
            info "Start it with: sudo systemctl start docker"
        else
            info "Start it with: sudo service docker start  or  sudo rc-service docker start"
        fi
        ERRORS=$((ERRORS + 1))
    fi
else
    fail "Docker is not installed"
    
    if [[ "${CHECK_ONLY}" == false ]]; then
        info "Installiere Docker..."
        
        case $PKG_MGR in
            apt)
                # Docker official GPG key
                pkg_install ca-certificates curl gnupg
                install -m 0755 -d /etc/apt/keyrings
                curl -fsSL https://download.docker.com/linux/${DISTRO_ID}/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg 2>/dev/null
                chmod a+r /etc/apt/keyrings/docker.gpg
                
                echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/${DISTRO_ID} $(. /etc/os-release && echo "${VERSION_CODENAME:-$(dpkg --print-architecture)}") stable" > /etc/apt/sources.list.d/docker.list
                
                apt-get update -qq
                apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
                ;;
            apk)
                apk add docker docker-cli docker-compose
                ;;
            dnf)
                dnf install -y dnf-plugins-core
                dnf config-manager --add-repo https://download.docker.com/linux/$(. /etc/os-release && echo "$ID")/docker-ce.repo 2>/dev/null || \
                dnf config-manager --add-repo https://download.docker.com/linux/centos/docker-ce.repo
                dnf install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
                ;;
            zypper)
                zypper install -y docker docker-compose
                ;;
        esac
        
        # Start Docker (systemd or OpenRC/service)
        if [[ "${HAS_SYSTEMD}" == true ]]; then
            systemctl enable docker
            systemctl start docker
        elif command -v rc-update &>/dev/null; then
            rc-update add docker default 2>/dev/null || true
            service docker start 2>/dev/null || rc-service docker start 2>/dev/null || true
        elif command -v service &>/dev/null; then
            service docker start 2>/dev/null || true
        fi
        ok "Docker installed and started"
    else
        ERRORS=$((ERRORS + 1))
    fi
fi

# Add the user to the docker group
if [[ "${SERVICE_USER}" == "root" ]]; then
    ok "The service runs as root - no docker group needed"
elif ! getent group docker &>/dev/null; then
    warn "The docker group does not exist - it will be created when Docker starts"
    WARNINGS=$((WARNINGS + 1))
elif id -nG "${SERVICE_USER}" 2>/dev/null | grep -qw docker; then
    ok "User '${SERVICE_USER}' is in the docker group"
else
    if [[ "${CHECK_ONLY}" == false ]]; then
        if command -v usermod &>/dev/null; then
            usermod -aG docker "${SERVICE_USER}"
        elif command -v addgroup &>/dev/null; then
            addgroup "${SERVICE_USER}" docker 2>/dev/null || true
        fi
        ok "User '${SERVICE_USER}' added to the docker group"
        warn "A new login is required for the group change to take effect"
    else
        warn "User '${SERVICE_USER}' is NOT in the docker group"
        info "Fix: sudo usermod -aG docker ${SERVICE_USER}"
        WARNINGS=$((WARNINGS + 1))
    fi
fi


# ============================================================================
# Phase 4: NVIDIA Container Toolkit
# ============================================================================

header "Phase 4: NVIDIA Container Toolkit"

if [[ "${IS_WSL}" == true ]]; then
    info "WSL2: GPU passthrough uses the Windows driver"
    info "The NVIDIA Container Toolkit is still required inside WSL2"
fi

check_nvidia_docker() {
    # Check whether the nvidia runtime is available in Docker
    if docker info 2>/dev/null | grep -qi "nvidia"; then
        return 0
    fi
    if [[ -f /etc/docker/daemon.json ]] && grep -q "nvidia" /etc/docker/daemon.json 2>/dev/null; then
        return 0
    fi
    if command -v nvidia-ctk &>/dev/null; then
        return 0
    fi
    return 1
}

if check_nvidia_docker; then
    ok "NVIDIA Container Toolkit detected"
    
    # Functional test
    if command -v docker &>/dev/null && docker info &>/dev/null; then
        info "Testing GPU access inside a container..."
        if docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi &>/dev/null; then
            ok "GPU access inside the Docker container works"
        else
            warn "GPU access inside the container failed"
            warn "You may need to restart the Docker daemon: service docker restart"
            WARNINGS=$((WARNINGS + 1))
        fi
    fi
else
    fail "NVIDIA Container Toolkit is not installed"
    
    if [[ "${CHECK_ONLY}" == false ]]; then
        info "Installiere NVIDIA Container Toolkit..."
        
        case $PKG_MGR in
            apt)
                curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
                    gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg 2>/dev/null
                curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
                    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' > \
                    /etc/apt/sources.list.d/nvidia-container-toolkit.list
                apt-get update -qq
                apt-get install -y nvidia-container-toolkit
                ;;
            dnf)
                curl -s -L https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo | \
                    tee /etc/yum.repos.d/nvidia-container-toolkit.repo >/dev/null
                dnf install -y nvidia-container-toolkit
                ;;
            zypper)
                zypper ar https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo
                zypper --gpg-auto-import-keys install -y nvidia-container-toolkit
                ;;
            apk)
                # Alpine: the NVIDIA Container Toolkit has to be installed manually
                # Official packages exist for apt/dnf/zypper only
                warn "Alpine: no official NVIDIA Container Toolkit package"
                info "Manual installation:"
                info "  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
                info ""
                info "Or: use a distribution with apt/dnf (Ubuntu, Fedora, etc.)"
                ERRORS=$((ERRORS + 1))
                ;;
        esac
        
        # Configure the Docker runtime (only if nvidia-ctk was installed)
        if command -v nvidia-ctk &>/dev/null; then
            nvidia-ctk runtime configure --runtime=docker
            # Restart Docker
            if [[ "${HAS_SYSTEMD}" == true ]]; then
                systemctl restart docker
            elif command -v service &>/dev/null; then
                service docker restart 2>/dev/null || rc-service docker restart 2>/dev/null || true
            fi
            ok "NVIDIA Container Toolkit installed and configured"
        fi
    else
        ERRORS=$((ERRORS + 1))
    fi
fi


# ============================================================================
# Phase 5: Python environment
# ============================================================================

header "Phase 5: Python-Umgebung"

# Check for Python 3.10+
PYTHON_CMD=""
for cmd in python3.12 python3.11 python3.10 python3; do
    if command -v $cmd &>/dev/null; then
        PY_VERSION=$($cmd --version 2>&1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
        PY_MAJOR=$(echo $PY_VERSION | cut -d. -f1)
        PY_MINOR=$(echo $PY_VERSION | cut -d. -f2)
        if [[ $PY_MAJOR -ge 3 && $PY_MINOR -ge 10 ]]; then
            PYTHON_CMD=$cmd
            break
        fi
    fi
done

if [[ -n "${PYTHON_CMD}" ]]; then
    ok "Python: $(${PYTHON_CMD} --version)"
else
    fail "Python 3.10+ not found"
    
    if [[ "${CHECK_ONLY}" == false ]]; then
        info "Installiere Python..."
        case $PKG_MGR in
            apt)    pkg_install python3 python3-pip python3-venv ;;
            apk)    apk add python3 py3-pip py3-virtualenv ;;
            dnf)    pkg_install python3 python3-pip ;;
            zypper) pkg_install python3 python3-pip python3-virtualenv ;;
        esac
        PYTHON_CMD=python3
        ok "Python installed: $(${PYTHON_CMD} --version)"
    else
        ERRORS=$((ERRORS + 1))
    fi
fi

# Check the venv module
if [[ -n "${PYTHON_CMD}" ]]; then
    if ${PYTHON_CMD} -m venv --help &>/dev/null; then
        ok "Python venv module available"
    else
        if [[ "${CHECK_ONLY}" == false ]]; then
            info "Installiere Python venv..."
            case $PKG_MGR in
                apt)
                    # Ubuntu 24.04 needs a version-specific package (e.g. python3.12-venv)
                    PY_SHORT=$(${PYTHON_CMD} --version 2>&1 | grep -oE '[0-9]+\.[0-9]+')
                    pkg_install "python${PY_SHORT}-venv" 2>/dev/null || pkg_install python3-venv
                    ;;
                apk)    apk add py3-virtualenv python3-dev ;;
                dnf)    pkg_install python3-devel ;;
                zypper) pkg_install python3-virtualenv ;;
            esac
        else
            warn "Python venv-Modul fehlt"
            WARNINGS=$((WARNINGS + 1))
        fi
    fi
fi


# ============================================================================
# Phase 6: directories & installation
# ============================================================================

header "Phase 6: installation"

if [[ "${CHECK_ONLY}" == true ]]; then
    info "Check mode - skipping the installation"
else
    # Installation directory
    info "Erstelle Verzeichnisse..."
    mkdir -p "${INSTALL_DIR}"
    mkdir -p "${CACHE_DIR}"
    mkdir -p "${INSTALL_DIR}/templates"
    mkdir -p "${INSTALL_DIR}/exports"
    
    # Copy the manager script (when present)
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    if [[ -f "${SCRIPT_DIR}/${MANAGER_SCRIPT}" ]]; then
        cp "${SCRIPT_DIR}/${MANAGER_SCRIPT}" "${INSTALL_DIR}/${MANAGER_SCRIPT}"
        # Translation file for the English UI (if it is missing the application
        # still runs and shows German)
        if [[ -f "${SCRIPT_DIR}/i18n/en.json" ]]; then
            mkdir -p "${INSTALL_DIR}/i18n"
            cp "${SCRIPT_DIR}/i18n/en.json" "${INSTALL_DIR}/i18n/en.json"
        fi
        ok "manager.py copied to ${INSTALL_DIR}"
    else
        warn "manager.py not found in the same directory"
        warn "Please copy it to ${INSTALL_DIR}/ manually"
    fi
    
    # Copy requirements.txt (when present)
    if [[ -f "${SCRIPT_DIR}/requirements.txt" ]]; then
        cp "${SCRIPT_DIR}/requirements.txt" "${INSTALL_DIR}/requirements.txt"
        ok "requirements.txt copied to ${INSTALL_DIR}"
    else
        # Fallback: generate requirements.txt
        cat > "${INSTALL_DIR}/requirements.txt" <<REQEOF
gradio>=6.19.0
docker
pyyaml
pandas
REQEOF
        ok "requirements.txt generated"
    fi
    
    # Check config.json: does it come from a different server?
    if [[ -f "${INSTALL_DIR}/config.json" ]]; then
        MODEL_COUNT=$(python3 -c "
import json
try:
    with open('${INSTALL_DIR}/config.json') as f:
        c = json.load(f)
    models = c.get('models', {})
    if isinstance(models, dict):
        print(len(models))
    elif isinstance(models, list):
        print(len(models))
    else:
        print(0)
except:
    print(0)
" 2>/dev/null)
        
        if [[ "${MODEL_COUNT}" -gt 0 ]]; then
            warn "config.json contains ${MODEL_COUNT} model(s) - possibly from a different server"
            warn "The GPU assignments, MIG config and hostnames may not match this system"
            echo
            echo "  Options:"
            echo "    a) Keep the config (e.g. when updating on the same server)"
            echo "    b) Reset the config (fresh installation, keeps token/keys/versions)"
            echo
            read -p "  Reset the config? [y/N] " -n 1 -r
            echo
            if [[ $REPLY =~ ^[jJyY]$ ]]; then
                # Create a backup
                cp "${INSTALL_DIR}/config.json" "${INSTALL_DIR}/config.json.backup-$(date +%Y%m%d-%H%M%S)"
                # Fresh config with the transferable settings
                python3 -c "
import json, secrets
with open('${INSTALL_DIR}/config.json') as f:
    old = json.load(f)
fresh = {
    'models': {},
    'hf_token': old.get('hf_token', ''),
    'litellm_api_key': old.get('litellm_api_key', '') or ('sk-' + secrets.token_hex(16)),
    'db_password': secrets.token_hex(16),
    'https_hostname': '',
    'https_email': old.get('https_email', ''),
    'https_admin_ips': old.get('https_admin_ips', ''),
    'acme_ca': old.get('acme_ca', ''),
    # Image versions stay empty: the manager then uses its built-in defaults,
    # which is the one place they are maintained.
    'vllm_version': '',
    'vllm_omni_version': '',
    'litellm_version': '',
    'caddy_version': '',
}
with open('${INSTALL_DIR}/config.json', 'w') as f:
    json.dump(fresh, f, indent=2)
print('Config reset (backup created)')
" 2>/dev/null
                ok "Config reset - models, hostname and GPU assignments removed"
                info "Behalten: HF-Token, Email, Admin-IPs, ACME-CA, Image-Versionen"
                info "Neu generiert: API-Key, DB-Passwort"
                
                # Remove the server-specific files
                for f in mig_config.json litellm-config.yaml Caddyfile prometheus.yml; do
                    if [[ -f "${INSTALL_DIR}/$f" ]]; then
                        mv "${INSTALL_DIR}/$f" "${INSTALL_DIR}/${f}.backup-$(date +%Y%m%d-%H%M%S)"
                    fi
                done
                rm -rf "${INSTALL_DIR}/grafana" 2>/dev/null
                ok "Generated configuration files backed up and removed"
                
                # Delete the PostgreSQL volume (old password)
                if docker volume ls -q 2>/dev/null | grep -q "litellm-db-data"; then
                    docker rm -f litellm-db 2>/dev/null
                    docker volume rm litellm-db-data 2>/dev/null
                    ok "PostgreSQL-Volume entfernt (neues Passwort generiert)"
                fi
            else
                info "Config kept - please review the GPU assignments in the manager"
            fi
        else
            ok "config.json present (no models configured)"
            # Make sure a DB password exists
            python3 -c "
import json, secrets
with open('${INSTALL_DIR}/config.json', 'r') as f:
    c = json.load(f)
changed = False
if not c.get('db_password'):
    c['db_password'] = secrets.token_hex(16)
    changed = True
if not c.get('litellm_api_key'):
    c['litellm_api_key'] = 'sk-' + secrets.token_hex(16)
    changed = True
if changed:
    with open('${INSTALL_DIR}/config.json', 'w') as f:
        json.dump(c, f, indent=2)
    print('DB password/API key added')
" 2>/dev/null
        fi
    else
        # Fresh installation - create a config with the base settings
        python3 -c "
import json, secrets
config = {
    'models': {},
    'hf_token': '',
    'litellm_api_key': 'sk-' + secrets.token_hex(16),
    'db_password': secrets.token_hex(16),
    'https_hostname': '',
    'https_email': '',
    'https_admin_ips': '',
    'acme_ca': '',
    # Image versions stay empty: the manager then uses its built-in defaults,
    # which is the one place they are maintained.
    'vllm_version': '',
    'vllm_omni_version': '',
    'litellm_version': '',
    'caddy_version': '',
    'monitoring_enabled': False,
    'monitoring_retention_days': 90,
    'grafana_password': secrets.token_hex(16),
    'alias_hostnames': [],
    'direct_route_keys': [],
}
with open('${INSTALL_DIR}/config.json', 'w') as f:
    json.dump(config, f, indent=2)
print('Initial config.json created')
" 2>/dev/null
        ok "Fresh installation - config.json created with DB password and API key"
    fi
    
    # Permissions
    chown -R "${SERVICE_USER}:${SERVICE_USER}" "${INSTALL_DIR}"
    # config.json holds the master key, the database password and the HF token
    if [[ -f "${INSTALL_DIR}/config.json" ]]; then
        chmod 600 "${INSTALL_DIR}/config.json"
    fi
    chown -R "${SERVICE_USER}:${SERVICE_USER}" "${CACHE_DIR}"
    ok "Directories created"
    
    # Python virtual environment
    info "Erstelle Python Virtual Environment..."
    if [[ -n "${PYTHON_CMD}" ]]; then
        # Helper: run as the service user (sudo, su or directly)
        run_as_user() {
            if [[ "${SERVICE_USER}" == "root" || "${SERVICE_USER}" == "$(whoami)" ]]; then
                "$@"
            elif command -v sudo &>/dev/null; then
                sudo -u "${SERVICE_USER}" "$@"
            else
                su -s /bin/sh "${SERVICE_USER}" -c "$(printf '%q ' "$@")"
            fi
        }
        
        # Alpine: pip may need build tools for native packages
        if [[ "${PKG_MGR}" == "apk" ]]; then
            apk add --quiet gcc musl-dev python3-dev linux-headers 2>/dev/null || true
        fi
        
        # Create the venv (installing missing packages automatically on failure)
        if ! run_as_user ${PYTHON_CMD} -m venv "${VENV_DIR}" 2>/dev/null; then
            warn "venv creation failed - installing the missing packages..."
            PY_SHORT=$(${PYTHON_CMD} --version 2>&1 | grep -oE '[0-9]+\.[0-9]+')
            case $PKG_MGR in
                apt)
                    apt-get update -qq
                    apt-get install -y "python${PY_SHORT}-venv" 2>/dev/null || \
                    apt-get install -y python3-venv
                    ;;
                apk)    apk add py3-virtualenv python3-dev ;;
                dnf)    dnf install -y python3-devel ;;
                zypper) zypper install -y python3-virtualenv ;;
            esac
            # Second attempt (clean up the old venv if necessary)
            rm -rf "${VENV_DIR}" 2>/dev/null || true
            run_as_user ${PYTHON_CMD} -m venv "${VENV_DIR}"
        fi
        
        # Install the packages from requirements.txt
        info "Installing the Python dependencies..."
        run_as_user "${VENV_DIR}/bin/pip" install --quiet --upgrade pip
        run_as_user "${VENV_DIR}/bin/pip" install --quiet -r "${INSTALL_DIR}/requirements.txt"
        
        ok "Python dependencies installed"
    fi
    
    # Systemd service OR fallback start script
    if [[ "${HAS_SYSTEMD}" == true ]]; then
        info "Erstelle Systemd-Service..."
        
        # Docker Desktop (WSL2) has no docker.service - only add the dependency when it exists
        if systemctl list-unit-files docker.service &>/dev/null 2>&1; then
            DOCKER_AFTER="After=network.target docker.service"
            DOCKER_REQUIRES="Requires=docker.service"
        else
            DOCKER_AFTER="After=network.target"
            DOCKER_REQUIRES="# Docker Desktop - no docker.service needed"
        fi
        
        # Determine the Docker socket for ReadWritePaths. DOCKER_HOST may point at
        # a different path (rootless Docker, Docker Desktop).
        DOCKER_SOCKET="/var/run/docker.sock"
        if [[ -n "${DOCKER_HOST:-}" && "${DOCKER_HOST}" == unix://* ]]; then
            DOCKER_SOCKET="${DOCKER_HOST#unix://}"
        fi
        if [[ ! -S "${DOCKER_SOCKET}" ]]; then
            warn "Docker socket ${DOCKER_SOCKET} not found - the unit template uses it anyway."
            warn "Adjust ReadWritePaths in the unit if your socket path differs."
        fi
        
        cat > "/etc/systemd/system/${SYSTEMD_SERVICE}.service" <<SERVICEEOF
[Unit]
Description=LLM Manager - web interface for vLLM deployments
${DOCKER_AFTER}
${DOCKER_REQUIRES}
# StartLimit* belongs in the [Unit] section (systemd ignores it in [Service]).
# Three failed starts within 60 s stop the restart loop.
StartLimitIntervalSec=60
StartLimitBurst=3

[Service]
Type=simple
User=${SERVICE_USER}
Group=docker
WorkingDirectory=${INSTALL_DIR}
Environment="LLM_MANAGER_CONFIG_DIR=${INSTALL_DIR}"
Environment="HF_CACHE_DIR=${CACHE_DIR}"
Environment="GRADIO_HOST=127.0.0.1"
Environment="GRADIO_PORT=7860"
# Secrets (e.g. HF_TOKEN) from a separate file - optional thanks to the leading "-".
EnvironmentFile=-${SERVICE_ENV_FILE}
ExecStart=${VENV_DIR}/bin/python ${INSTALL_DIR}/manager.py
Restart=on-failure
RestartSec=10

# Security hardening
# ProtectSystem=strict makes the whole file system read-only. Every path the
# service has to write to MUST be listed in ReadWritePaths - including the
# Docker socket: connect() on a Unix socket requires write permission on its
# inode. Without this entry the manager cannot reach Docker and fails to start
# with "Docker not available".
NoNewPrivileges=true
ProtectHome=read-only
ProtectSystem=strict
ReadWritePaths=${INSTALL_DIR} ${CACHE_DIR} ${DOCKER_SOCKET}
PrivateTmp=true

[Install]
WantedBy=multi-user.target
SERVICEEOF
        
        # WSL2: add the nvidia-smi PATH to the service
        if [[ "${IS_WSL}" == true && -d /usr/lib/wsl/lib ]]; then
            sed -i '/GRADIO_PORT/a Environment="PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib"' \
                "/etc/systemd/system/${SYSTEMD_SERVICE}.service"
        fi
        
        systemctl daemon-reload
        ok "Systemd service created: ${SYSTEMD_SERVICE}"
    else
        # Fallback: start/stop scripts (for WSL2 without systemd, containers, etc.)
        info "Kein systemd — erstelle Start/Stop-Scripte..."
        
        cat > "${INSTALL_DIR}/start.sh" <<'STARTEOF'
#!/bin/bash
# LLM Manager - start script (fallback without systemd)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LLM_MANAGER_CONFIG_DIR="${SCRIPT_DIR}"
STARTEOF
        # Variables that should be expanded
        cat >> "${INSTALL_DIR}/start.sh" <<STARTEOF
export HF_CACHE_DIR="${CACHE_DIR}"
export GRADIO_HOST="127.0.0.1"
export GRADIO_PORT="7860"
PIDFILE="${INSTALL_DIR}/manager.pid"
LOGFILE="${INSTALL_DIR}/manager.log"
STARTEOF
        cat >> "${INSTALL_DIR}/start.sh" <<'STARTEOF'

# WSL2: extend the nvidia-smi PATH
if [[ -d /usr/lib/wsl/lib ]]; then
    export PATH="${PATH}:/usr/lib/wsl/lib"
fi

# Check Docker
if ! docker info &>/dev/null; then
    echo "Docker is not running. Please start it:"
    echo "   sudo service docker start"
    exit 1
fi

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Manager is already running (PID $(cat "$PIDFILE"))"
    echo "   Stop it with: bash stop.sh"
    exit 1
fi

echo "Starting LLM Manager..."
nohup "${SCRIPT_DIR}/venv/bin/python" "${SCRIPT_DIR}/manager.py" \
    >> "$LOGFILE" 2>&1 &
echo $! > "$PIDFILE"
echo "Started (PID $!, log: $LOGFILE)"
echo ""
echo "   SSH-Tunnel: ssh -L 7860:localhost:7860 user@$(hostname)"
echo "   Browser:    http://localhost:7860"
echo "   Stop:       bash ${SCRIPT_DIR}/stop.sh"
STARTEOF
        chmod +x "${INSTALL_DIR}/start.sh"
        
        cat > "${INSTALL_DIR}/stop.sh" <<STOPEOF
#!/bin/bash
# LLM Manager - stop script
PIDFILE="${INSTALL_DIR}/manager.pid"

if [[ -f "\$PIDFILE" ]]; then
    PID=\$(cat "\$PIDFILE")
    if kill -0 "\$PID" 2>/dev/null; then
        kill "\$PID"
        rm -f "\$PIDFILE"
        echo "Manager stopped (PID \$PID)"
    else
        rm -f "\$PIDFILE"
        echo "The process was no longer running"
    fi
else
        echo "No PID file found - the manager is probably not running"
fi
STOPEOF
        chmod +x "${INSTALL_DIR}/stop.sh"
        
        # Log viewer script
        cat > "${INSTALL_DIR}/logs.sh" <<LOGEOF
#!/bin/bash
# LLM Manager - log viewer
tail -f "${INSTALL_DIR}/manager.log"
LOGEOF
        chmod +x "${INSTALL_DIR}/logs.sh"
        
        chown -R "${SERVICE_USER}:${SERVICE_USER}" "${INSTALL_DIR}/start.sh" "${INSTALL_DIR}/stop.sh" "${INSTALL_DIR}/logs.sh"
        ok "Start/stop scripts created: ${INSTALL_DIR}/{start,stop,logs}.sh"
    fi
fi


# ============================================================================
# Phase 7: firewall check
# ============================================================================

header "Phase 7: Sicherheitscheck"

info "Checking that port 7860 is NOT reachable from outside..."

# Check iptables / nftables
FIREWALL_OK=true
if command -v ufw &>/dev/null; then
    if ufw status 2>/dev/null | grep -q "7860.*ALLOW.*Anywhere"; then
        warn "UFW: port 7860 is reachable from outside!"
        warn "Remove it with: sudo ufw delete allow 7860"
        FIREWALL_OK=false
        WARNINGS=$((WARNINGS + 1))
    else
        ok "UFW: port 7860 is not open"
    fi
elif command -v firewall-cmd &>/dev/null; then
    if firewall-cmd --list-ports 2>/dev/null | grep -q "7860"; then
        warn "firewalld: port 7860 is reachable from outside!"
        FIREWALL_OK=false
        WARNINGS=$((WARNINGS + 1))
    else
        ok "firewalld: port 7860 is not open"
    fi
elif command -v iptables &>/dev/null; then
    if iptables -L INPUT -n 2>/dev/null | grep -q "7860"; then
        warn "iptables: port 7860 might be reachable from outside!"
        warn "Check it with: sudo iptables -L INPUT -n | grep 7860"
        FIREWALL_OK=false
        WARNINGS=$((WARNINGS + 1))
    else
        ok "iptables: no rule found for port 7860"
    fi
fi

if [[ "${FIREWALL_OK}" == true ]]; then
    ok "The manager binds to localhost (127.0.0.1) only - safe"
fi

info "Access is exclusively through an SSH tunnel"


# ============================================================================
# Phase 8: monitoring prerequisites (optional)
# ============================================================================

header "Phase 8: Monitoring (optional)"

# Check the DCGM service
if systemctl list-unit-files nvidia-dcgm.service &>/dev/null 2>&1; then
    ok "nvidia-dcgm service found"
    
    if systemctl is-active nvidia-dcgm &>/dev/null; then
        ok "nvidia-dcgm is already running"
    else
    info "Enabling and starting nvidia-dcgm..."
        systemctl enable nvidia-dcgm 2>/dev/null
        systemctl start nvidia-dcgm 2>/dev/null
        if systemctl is-active nvidia-dcgm &>/dev/null; then
            ok "nvidia-dcgm started"
        else
            warn "nvidia-dcgm could not be started - GPU monitoring may be limited"
        fi
    fi
else
    warn "nvidia-dcgm is not installed - GPU power/temperature monitoring unavailable"
    info "Installation: apt install datacenter-gpu-manager (preinstalled on DGX systems)"
fi

# iptables rule for the DCGM exporter (port 9400)
if command -v iptables &>/dev/null; then
    # Check whether the rule already exists
    if iptables -C DOCKER-USER -p tcp --dport 9400 -j ACCEPT 2>/dev/null; then
        ok "iptables rule for the DCGM exporter already present"
    else
        info "Adding the iptables rule for the DCGM exporter..."
        iptables -I DOCKER-USER -p tcp --dport 9400 -j ACCEPT 2>/dev/null
        if [ $? -eq 0 ]; then
            ok "iptables rule added (DOCKER-USER, port 9400)"
            # Make it persistent
            if command -v netfilter-persistent &>/dev/null; then
                netfilter-persistent save 2>/dev/null
                ok "iptables-Regel persistent gespeichert"
            else
                mkdir -p /etc/iptables 2>/dev/null
                iptables-save > /etc/iptables/rules.v4 2>/dev/null
                if [ $? -eq 0 ]; then
                    ok "iptables-Regel persistent gespeichert (/etc/iptables/rules.v4)"
                else
                    warn "iptables rule added, but not saved persistently"
                    info "Manually: sudo mkdir -p /etc/iptables && sudo sh -c 'iptables-save > /etc/iptables/rules.v4'"
                fi
            fi
        else
            warn "iptables rule could not be added (DOCKER-USER chain missing?)"
            info "Docker has to be started first. Run this again after the first Docker start:"
            info "  sudo iptables -I DOCKER-USER -p tcp --dport 9400 -j ACCEPT"
        fi
    fi
fi

# Image names are read from manager.py, so these hints always name what the
# manager actually runs. The fallbacks apply only when manager.py is missing.
manager_default() {
    sed -n "s/^$1 = \"\([^\"]*\)\".*/\1/p" "${SCRIPT_DIR}/${MANAGER_SCRIPT}" 2>/dev/null | head -1
}
manager_field() {
    sed -n "s/^    $1: str = \"\([^\"]*\)\".*/\1/p" "${SCRIPT_DIR}/${MANAGER_SCRIPT}" 2>/dev/null | head -1
}
IMG_VLLM="$(manager_default DEFAULT_VLLM_IMAGE)";          IMG_VLLM="${IMG_VLLM:-vllm/vllm-openai:v0.35.0}"
IMG_OMNI="$(manager_default DEFAULT_VLLM_OMNI_IMAGE)";     IMG_OMNI="${IMG_OMNI:-vllm/vllm-omni:v0.34.0}"
IMG_LITELLM="$(manager_default DEFAULT_LITELLM_IMAGE)";    IMG_LITELLM="${IMG_LITELLM:-ghcr.io/berriai/litellm:v1.113.1}"
IMG_LITELLM_DB="$(manager_default DEFAULT_LITELLM_DB_IMAGE)"; IMG_LITELLM_DB="${IMG_LITELLM_DB:-ghcr.io/berriai/litellm-database:v1.113.1}"
IMG_CADDY="$(manager_default DEFAULT_CADDY_IMAGE)";        IMG_CADDY="${IMG_CADDY:-caddy:2.11.9}"
VER_PROMETHEUS="$(manager_field prometheus_version)";      VER_PROMETHEUS="${VER_PROMETHEUS:-v3.16.0}"
VER_GRAFANA="$(manager_field grafana_version)";            VER_GRAFANA="${VER_GRAFANA:-13.4.0}"
IMG_DCGM="nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-distroless"

# Monitoring Docker images (informational only, not pulled automatically)
info "Monitoring images (pull manually if you want monitoring):"
info "  docker pull prom/prometheus:${VER_PROMETHEUS}"
info "  docker pull grafana/grafana:${VER_GRAFANA}"
info "  docker pull ${IMG_DCGM}"


# ============================================================================
# Summary
# ============================================================================

header "Zusammenfassung"

echo
if [[ ${ERRORS} -gt 0 ]]; then
    fail "${ERRORS} error(s) found - please fix them and run this again"
    echo
    exit 1
elif [[ ${WARNINGS} -gt 0 ]]; then
    warn "${WARNINGS} warning(s) - the system should work, but please review them"
else
    ok "All checks passed!"
fi

echo
if [[ "${CHECK_ONLY}" == false ]]; then
    echo -e "${GREEN}═══════════════════════════════════════════════════${NC}"
    echo -e "${GREEN}  Installation complete!${NC}"
    echo -e "${GREEN}═══════════════════════════════════════════════════${NC}"
    echo
    
    if [[ "${IS_WSL}" == true ]]; then
        echo "  WSL2 environment detected"
        echo
    fi
    
    echo "  Next steps:"
    echo
    
    if [[ "${HAS_SYSTEMD}" == true ]]; then
        echo "  1. Start the manager:"
        echo "     sudo systemctl start ${SYSTEMD_SERVICE}"
        echo "     sudo systemctl enable ${SYSTEMD_SERVICE}  # autostart"
        echo
        echo "  View the logs:"
        echo "     journalctl -u ${SYSTEMD_SERVICE} -f"
    else
        echo "  1. Start the manager:"
        echo "     sudo bash ${INSTALL_DIR}/start.sh"
        echo
        echo "  Stop the manager:"
        echo "     sudo bash ${INSTALL_DIR}/stop.sh"
        echo
        echo "  View the logs:"
        echo "     bash ${INSTALL_DIR}/logs.sh"
    fi
    echo
    
    if [[ "${IS_WSL}" == true ]]; then
        echo "  2. Open it in the Windows browser:"
        echo "     http://localhost:7860"
        echo "     (WSL2 forwards localhost automatically)"
    else
        echo "  2. Open an SSH tunnel (on your local machine):"
        echo "     ssh -L 7860:localhost:7860 ${SERVICE_USER}@$(hostname -f 2>/dev/null || hostname)"
        echo
        echo "  3. Open it in a browser:"
        echo "     http://localhost:7860"
    fi
    echo
    echo "  Manual start (for testing):"
    echo "     cd ${INSTALL_DIR} && ${VENV_DIR}/bin/python manager.py"
    echo
    echo "  Pull the Docker images (base):"
    echo "     sudo docker pull ${IMG_VLLM}"
    echo "     sudo docker pull ${IMG_OMNI}        # only for TTS and image models"
    echo "     sudo docker pull ${IMG_LITELLM}"
    echo "     sudo docker pull ${IMG_LITELLM_DB}  # used once virtual keys exist"
    echo "     sudo docker pull postgres:16-alpine"
    echo "     sudo docker pull ${IMG_CADDY}"
    echo
    echo "  Pull the Docker images (monitoring, optional):"
    echo "     sudo docker pull prom/prometheus:${VER_PROMETHEUS}"
    echo "     sudo docker pull grafana/grafana:${VER_GRAFANA}"
    echo "     sudo docker pull ${IMG_DCGM}"
    echo
else
    echo "  (Check mode - nothing was changed)"
fi
