

import json
import time
import sys
import os
sys.path.insert(0, ".")

from predict import predict_flood
import paho.mqtt.client as mqtt
from twilio.rest import Client

# ── Twilio WhatsApp Config ────────────────────────────────────────
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")       # from twilio.com/console
TWILIO_AUTH_TOKEN  = os.getenv("TWILIO_AUTH_TOKEN")         # from twilio.com/console
TWILIO_FROM        = os.getenv("TWILIO_FROM")  # Twilio sandbox number
TWILIO_TO          = os.getenv("TWILIO_TO")  # your WhatsApp number with country code

# ── MQTT Config ───────────────────────────────────────────────────
BROKER     = os.getenv("BROKER")
PORT = int(os.getenv("PORT", 5000))
TOPIC_IN   = os.getenv("TOPIC_IN")
TOPIC_OUT  = os.getenv("TOPIC_OUT")

# ── Cooldown: only send WhatsApp once every 5 minutes ─────────────
ALERT_COOLDOWN_SEC = 300
last_alert_time    = 0

# ── Colors ────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def send_whatsapp(alert, data):
    """Send WhatsApp alert via Twilio."""
    global last_alert_time
    now = time.time()

    if now - last_alert_time < ALERT_COOLDOWN_SEC:
        remaining = int(ALERT_COOLDOWN_SEC - (now - last_alert_time))
        print(f"{YELLOW}[WhatsApp] Cooldown active — {remaining}s remaining{RESET}")
        return

    message = (
        f"🚨 *FLOOD ALERT* 🚨\n"
        f"─────────────────────\n"
        f"📍 Status     : {alert}\n"
        f"💧 Water Level: {data.get('water_level_m', 'N/A')} m\n"
        f"🌧️ Rainfall   : {data.get('rainfall_24h_mm', 'N/A')} mm\n"
        f"🌱 Soil Moist : {data.get('soil_moisture_pct', 'N/A')} %\n"
        f"🌊 Flow Vel   : {data.get('flow_velocity_ms', 'N/A')} m/s\n"
        f"🔬 Turbidity  : {data.get('turbidity_ntu', 'N/A')} NTU\n"
        f"─────────────────────\n"
        f"⚠️ Take immediate action!\n"
        f"🕒 {time.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        msg = client.messages.create(
            from_=TWILIO_FROM,
            to=TWILIO_TO,
            body=message
        )
        last_alert_time = now
        print(f"{RED}{BOLD}[WhatsApp] ALERT SENT! SID: {msg.sid}{RESET}")
    except Exception as e:
        print(f"{RED}[WhatsApp] Failed to send: {e}{RESET}")


def on_connect(client, userdata, flags, rc, props=None):
    if rc == 0:
        print(f"{GREEN}[MQTT] Connected to {BROKER}{RESET}")
        client.subscribe(TOPIC_IN)
        print(f"[MQTT] Listening on {TOPIC_IN}")
    else:
        print(f"{RED}[MQTT] Failed: rc={rc}{RESET}")


def on_message(client, userdata, msg):
    print(f"\n{'─'*50}")
    print(f"{BOLD}[ESP32]{RESET} {msg.payload.decode()}")

    try:
        data = json.loads(msg.payload.decode())
    except Exception as e:
        print(f"{RED}[ERROR] Bad JSON: {e}{RESET}")
        return

    # ── Run ML prediction ─────────────────────────────────────────
    try:
        result = predict_flood(
            water_level_m     = float(data.get("water_level_m",     0)),
            rainfall_24h_mm   = float(data.get("rainfall_24h_mm",   0)),
            soil_moisture_pct = float(data.get("soil_moisture_pct", 0)),
            flow_velocity_ms  = float(data.get("flow_velocity_ms",  0)),
            turbidity_ntu     = float(data.get("turbidity_ntu",     0)),
        )
    except Exception as e:
        print(f"{RED}[ERROR] predict_flood failed: {e}{RESET}")
        return

    alert = result["alert_level"]
    probs = result["probabilities"]

    color = GREEN if alert == "NORMAL" else YELLOW if alert == "WATCH" else RED
    print(f"{BOLD}[ML]{RESET} {color}{alert}{RESET}  "
          f"N={probs['NORMAL']:.2f} W={probs['WATCH']:.2f} A={probs['ALERT']:.2f}")

    # ── Publish result back to ESP32 ─────────────────────────────
    response = {
        "alert_level":   alert,
        "probabilities": probs,
        "timestamp":     time.strftime("%H:%M:%S"),
    }
    client.publish(TOPIC_OUT, json.dumps(response), qos=1)
    print(f"[MQTT] Published result → {TOPIC_OUT}")

    # ── Send WhatsApp if ALERT ────────────────────────────────────
    if alert == "ALERT":
        send_whatsapp(alert, data)


def main():
    print(f"{BOLD}FloodSense MQTT Bridge + WhatsApp Alerts{RESET}")
    print(f"  Broker : {BROKER}:{PORT}")
    print(f"  Listen : {TOPIC_IN}")
    print(f"  Publish: {TOPIC_OUT}")
    print(f"  Alert  : WhatsApp → {TWILIO_TO}")
    print("─" * 50)

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                             client_id="flood-bridge", clean_session=True)
        client.on_connect = on_connect
        client.on_message = on_message
        client.connect(BROKER, PORT, keepalive=60)
        client.loop_forever()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Stopped.{RESET}")
    except Exception as e:
        print(f"{RED}Fatal: {e}{RESET}")


if __name__ == "__main__":
    main()
