#!/bin/bash

# ============================================================================== #
# --------------------------- SENSOR FRONT-END SETUP --------------------------- #
# Description: Set up the environment to run the RFID reader code on a Debian    # 
# based Raspberry Pi. The script assumes that the front-end code is already      #
# present on the board. Run this script from the repository root.                #
# ============================================================================== #

set -e  # Exit immediately if any command fails (keeps things predictable)

#    ------------------------------ Variables -------------------------------    #
DESIRED_PORT=18300                   # Port for the MQTT broker.                 
CONFIG_FILE="./mqtt.conf"            # Local Mosquitto configuration file path.  
ENV_NAME="frontend"                  # Python virtual environment name.          
IFACE_DEFAULT="eth0"                 # Default wired interface on Raspberry Pi.  
LAN_IP="10.0.0.1"                    # Static IP to assign on the reader network.
LAN_NETMASK="255.255.255.0"          # Netmask for the small LAN.                
DHCP_START="10.0.0.2"                # DHCP range start (for the RFID reader).   
DHCP_END="10.0.0.4"                  # DHCP range end (tiny pool is enough).     
DHCP_LEASE="12h"                     # DHCP lease time.                          

#    ------------------------------ Privileges -------------------------------   #
# Many steps need root (apt, ip, dnsmasq). If not root, re-run with sudo.        #
if [[ $EUID -ne 0 ]]; then
  echo "[i] Re-running with sudo privileges..."
  exec sudo bash "$0" "$@"
fi

#    ----------------------------- Time Set Up ------------------------------    #
# Goal: Use NTP if available. If not synchronized, allow manual time entry       #
# (useful for accurate timestamps in logs and data captures).                    #
echo "[i] Checking time synchronization..."
if ! timedatectl show | grep -q 'NTPSynchronized=yes'; then
  echo "[!] NTP not synchronized."
  # Get ISO 8601-like format: YYYY-MM-DD HH:MM:SS
DAT="$(date '+%Y-%m-%d %H:%M:%S')"
                      # Current date/time shown as a hint.       
  read -r -p "Enter the correct time (press Enter to keep [$DAT]): " CORRECT_TIME
  CORRECT_TIME=${CORRECT_TIME:-$DAT}  # Default to current time if empty.        
  timedatectl set-ntp false           # Temporarily disable NTP to set time.     
  timedatectl set-time "$CORRECT_TIME"
  timedatectl set-ntp true            # Re-enable NTP so it can sync later.      
else
  echo "[✓] NTP is synchronized."
fi

#    ----------------------------- Dependencies -----------------------------    #
# Basic packages for Python, MQTT (Mosquitto), DHCP (dnsmasq), and Git.          #
echo "[i] Installing system dependencies (this may take a moment)..."
apt update -y
apt upgrade -y
apt install -y python3-venv python3-pip mosquitto mosquitto-clients dnsmasq git

#    -------------------------- Virtual Environment -------------------------    #
# Creates and activates a dedicated Python env, then installs project deps.      #
echo "[i] Creating Python virtual environment: ${ENV_NAME}"
if [[ ! -d "$ENV_NAME" ]]; then
  python3 -m venv "$ENV_NAME"
fi
# shellcheck disable=SC1091
source "$ENV_NAME/bin/activate"
if [[ -f requirements.txt ]]; then
  echo "[i] Installing Python requirements..."
  pip install --upgrade pip
  pip install -r requirements.txt
else
  echo "[!] requirements.txt not found. Skipping Python package installation."
fi

#    -------------------------- MQTT Set Up Script --------------------------    #
#     _________________________ Package Management _________________________     #
# (Already installed above; keep this check for clarity and idempotency.)        #
if ! dpkg -l | grep -q "^ii  mosquitto "; then
  echo "[i] Installing Mosquitto..."
  apt-get update -y
  apt-get install -y mosquitto mosquitto-clients
fi

#     _________________________ Configuration File _________________________     #
# We keep a local config file in the repo for simplicity. Mosquitto will be      #
# started directly with this file (no system service changes required).          #
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "[i] Creating local Mosquitto config: $CONFIG_FILE"
  cat > "$CONFIG_FILE" <<EOF
# Local Mosquitto config for the RFID front-end
allow_anonymous true
listener ${DESIRED_PORT} 0.0.0.0
protocol mqtt
EOF
else
  echo "[i] Configuration file already exists. Skipping creation."
fi

#     _________________________ Service Management _________________________     #
# Start Mosquitto in the background using our local config.                      #
echo "[i] Starting Mosquitto with config: $CONFIG_FILE"
# Kill any previous mosquitto (only ones we started) to avoid port conflicts.
pkill -f "mosquitto -c" 2>/dev/null || true
# Add a delay and verification step
echo "[i] Waiting for Mosquitto to initialize..."
sleep 5
# Check if Mosquitto is running
if ! pgrep -f "mosquitto -c $CONFIG_FILE" > /dev/null; then
  echo "[!] Error: Mosquitto failed to start. Trying to restart..."
  mosquitto -c "$CONFIG_FILE" -v -d
  sleep 2
fi

# Check if the port is available
if netstat -tuln | grep -q ":${DESIRED_PORT}"; then
  echo "[✓] Mosquitto running on port ${DESIRED_PORT}"
else
  echo "[!] Warning: Port ${DESIRED_PORT} doesn't appear to be open."
  echo "[i] Checking for port conflicts..."
  netstat -tuln | grep ":${DESIRED_PORT}" || echo "No conflicts found"
fi

# Add retry logic for the mosquitto_pub command
echo "[i] Sending initial command to RFID reader..."
MAX_RETRIES=3
for i in $(seq 1 $MAX_RETRIES); do
  if mosquitto_pub -t rfid/c -h localhost -p "${DESIRED_PORT}" -m '{"command": "start", "command_id": "123", "payload": {"doNotPersistState": true}}'; then
    echo "[✓] Command sent successfully!"
    break
  else
    echo "[!] Attempt $i failed. Retrying in 2 seconds..."
    sleep 2
    if [ $i -eq $MAX_RETRIES ]; then
      echo "[!] Failed to connect to MQTT broker after $MAX_RETRIES attempts."
      echo "    You can continue setup and try manually with: mosquitto_pub -t rfid/c -h localhost -p ${DESIRED_PORT} -m '{\"command\": \"start\"}'"
    fi
  fi
done

#    -------------------------- Set Up Permissions --------------------------    #
# Give ownership of the CURRENT repository directory to the invoking user.       #
# (Safer than chown'ing a hardcoded /frontend path.)                             #
CALLER_UID=${SUDO_UID:-0}
CALLER_GID=${SUDO_GID:-0}
REPO_DIR="$(pwd)"
if [[ $CALLER_UID -ne 0 ]]; then
  echo "[i] Adjusting repo permissions for the invoking user..."
  chown -R "$CALLER_UID:$CALLER_GID" "$REPO_DIR"
fi

#    ------------------------------ Networking ------------------------------    #
# Set up a tiny, isolated LAN on a chosen interface to talk to the RFID reader.  #
# We avoid stopping system DNS; dnsmasq will bind only to the chosen interface.  #
echo "[i] Available network interfaces:"
ip -o link show | awk -F': ' '{print "  - "$2}'
read -r -p "Enter the interface connected to the RFID reader [${IFACE_DEFAULT}]: " IFACE
IFACE=${IFACE:-$IFACE_DEFAULT}

echo "[i] Assigning static IP ${LAN_IP}/24 to ${IFACE} (idempotent)..."
if ! ip addr show dev "$IFACE" | grep -q "$LAN_IP"; then
  ip addr add "${LAN_IP}/24" dev "$IFACE" || true
fi

echo "[i] Starting dnsmasq for DHCP on ${IFACE} (${DHCP_START}–${DHCP_END})..."
# Kill any previous ad-hoc dnsmasq we might have started.
pkill -f "dnsmasq --interface=${IFACE}" 2>/dev/null || true
dnsmasq \
  --interface="${IFACE}" \
  --bind-interfaces \
  --dhcp-range="${DHCP_START},${DHCP_END},${LAN_NETMASK},${DHCP_LEASE}" \
  --dhcp-option=3,"${LAN_IP}" \
  --dhcp-option=6,"${LAN_IP}" \
  --log-dhcp || {
    echo "[!] dnsmasq failed to start. Is another DHCP server running on ${IFACE}?"
    echo "    You can inspect logs with: journalctl -u dnsmasq (if running as a service)."
  }

echo "[i] Final verification of MQTT connectivity..."
if mosquitto_pub -t rfid/c -h localhost -p "${DESIRED_PORT}" -m '{"command": "start", "command_id" : "123", "payload": {"doNotPersistState": true}}'; then
  echo "[✓] MQTT communication verified!"
else
  echo "[!] Warning: Final MQTT verification failed. The system might not be fully operational."
  echo "    You can manually check with: mosquitto_pub -t rfid/c -h localhost -p ${DESIRED_PORT} -m '{\"command\": \"start\"}'"
fi

#    ---------------------- Activate Environment & End ----------------------    #
# Reactivate the environment (useful if the user runs this script and keeps the  #
# shell open).                                                                    #
# shellcheck disable=SC1091
source "$ENV_NAME/bin/activate"

echo
echo "============================== SUMMARY =================================="
echo "  ✓ Python venv:     ${ENV_NAME} (activate with: source ${ENV_NAME}/bin/activate)"
echo "  ✓ MQTT broker:     tcp://$(hostname -I | awk '{print $1}'):${DESIRED_PORT}"
echo "  ✓ Interface:       ${IFACE}  | Static IP: ${LAN_IP}  | DHCP: ${DHCP_START}-${DHCP_END}"
echo "=========================================================================="
echo "Set up complete!"
# ============================================================================== #