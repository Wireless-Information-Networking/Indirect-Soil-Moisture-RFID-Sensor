#!/bin/bash

# ============================================================================== #
# ---------------------------- BACKEND MQTT SETUP ------------------------------ #
# Description: Set up MQTT broker on the backend PC for RFID distance           #
# estimation system. Run this on your backend computer (158.109.73.184).         #
# ============================================================================== #

set -e  # Exit on error

echo "============================================================"
echo "RFID Backend MQTT Broker Setup"
echo "============================================================"

# Check if running with sudo privileges for some commands
if [ "$EUID" -ne 0 ]; then 
    echo "[!] This script requires sudo privileges for some operations."
    echo "    You will be prompted for your password when needed."
fi

# ---------------------- Install Mosquitto ----------------------
echo
echo "[1/5] Installing Mosquitto MQTT broker..."
sudo apt update
sudo apt install -y mosquitto mosquitto-clients

# ---------------------- Configure Mosquitto ----------------------
echo
echo "[2/5] Configuring Mosquitto..."

# Backup original config if it exists
if [ -f /etc/mosquitto/mosquitto.conf ]; then
    sudo cp /etc/mosquitto/mosquitto.conf /etc/mosquitto/mosquitto.conf.bak
    echo "[i] Original config backed up to mosquitto.conf.bak"
fi

# Create custom config
sudo tee /etc/mosquitto/conf.d/rfid_backend.conf > /dev/null <<EOF
# RFID Backend MQTT Configuration
listener 1883 0.0.0.0
allow_anonymous true
max_connections -1
EOF

echo "[✓] Configuration created at /etc/mosquitto/conf.d/rfid_backend.conf"

# ---------------------- Start and Enable Mosquitto ----------------------
echo
echo "[3/5] Starting Mosquitto service..."
sudo systemctl restart mosquitto
sudo systemctl enable mosquitto

sleep 2

# Verify service is running
if sudo systemctl is-active --quiet mosquitto; then
    echo "[✓] Mosquitto is running"
else
    echo "[!] Warning: Mosquitto failed to start"
    echo "    Check logs with: sudo journalctl -u mosquitto -n 50"
    exit 1
fi

# ---------------------- Configure Firewall ----------------------
echo
echo "[4/5] Configuring firewall..."

# Detect which firewall is in use
if command -v ufw &> /dev/null; then
    echo "[i] Detected UFW firewall"
    sudo ufw allow 1883/tcp
    echo "[✓] UFW rule added for port 1883"
elif command -v firewall-cmd &> /dev/null; then
    echo "[i] Detected firewalld"
    sudo firewall-cmd --permanent --add-port=1883/tcp
    sudo firewall-cmd --reload
    echo "[✓] Firewalld rule added for port 1883"
else
    echo "[i] No firewall detected (ufw/firewalld)"
    echo "    If you're using iptables, manually allow port 1883"
fi

# ---------------------- Verify Setup ----------------------
echo
echo "[5/5] Verifying setup..."

# Check if port 1883 is listening
if sudo ss -tuln | grep -q ":1883"; then
    echo "[✓] Mosquitto is listening on port 1883"
else
    echo "[!] Warning: Port 1883 is not listening"
    exit 1
fi

# Test local connection
echo "[i] Testing local MQTT connection..."
if mosquitto_pub -h localhost -p 1883 -t test -m "setup_test" 2>/dev/null; then
    echo "[✓] Local MQTT publish successful"
else
    echo "[!] Warning: Local MQTT test failed"
fi

# Get local IP addresses
LOCAL_IP=$(hostname -I | awk '{print $1}')

echo
echo "============================================================"
echo "                    SETUP COMPLETE"
echo "============================================================"
echo "  ✓ Mosquitto MQTT broker installed and running"
echo "  ✓ Listening on: 0.0.0.0:1883 (all interfaces)"
echo "  ✓ Local IP: ${LOCAL_IP}"
echo "  ✓ Firewall configured"
echo "============================================================"
echo
echo "Next steps:"
echo "  1. Update BACKEND_MQTT_BROKER in main_frontend.py to: ${LOCAL_IP}"
echo "  2. Test from Raspberry Pi with:"
echo "     mosquitto_pub -h ${LOCAL_IP} -p 1883 -t test -m 'hello'"
echo "  3. Start backend with: python main_backend.py"
echo "============================================================"

# ---------------------- Troubleshooting Info ----------------------
echo
echo "Troubleshooting commands:"
echo "  • Check service status: sudo systemctl status mosquitto"
echo "  • View logs: sudo journalctl -u mosquitto -f"
echo "  • Test connection: mosquitto_sub -h localhost -p 1883 -t '#'"
echo "  • Check listening ports: sudo ss -tuln | grep 1883"
echo "  • Restart service: sudo systemctl restart mosquitto"
echo "============================================================"