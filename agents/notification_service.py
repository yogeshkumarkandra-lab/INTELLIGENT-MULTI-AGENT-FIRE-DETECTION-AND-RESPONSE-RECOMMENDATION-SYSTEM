
import os
import time
import threading
import smtplib

from email.message import EmailMessage
from email.utils import formataddr
from dotenv import load_dotenv

load_dotenv()

GMAIL_SENDER = os.getenv("GMAIL_SENDER", "")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "").replace(" ", "")

OWNER_EMAIL = os.getenv("OWNER_EMAIL", "")
FIRE_STATION_EMAIL = os.getenv("FIRE_STATION_EMAIL", "")
EMERGENCY_CONTACT_EMAIL = os.getenv("EMERGENCY_CONTACT_EMAIL", "")

EMAIL_DRY_RUN = os.getenv("EMAIL_DRY_RUN", "true").lower() == "true"

NOTIFICATION_COOLDOWN = 300

last_notification_times = {}
notification_lock = threading.Lock()


def send_gmail_alert(subject, message, recipient_name, recipient_email):

    if EMAIL_DRY_RUN:
        print("\nEMAIL DRY RUN")
        print("Recipient name:", recipient_name)
        print("To:", recipient_email)
        print("Subject:", subject)
        print(message)

        return {
            "status": "Dry run",
            "recipient": recipient_name,
            "email": recipient_email
        }

    if not GMAIL_SENDER or not GMAIL_APP_PASSWORD or not recipient_email:
        return {
            "status": "Failed",
            "recipient": recipient_name,
            "reason": "Gmail credentials or recipient email is missing"
        }

    try:
        email = EmailMessage()
        email["Subject"] = subject
        email["From"] = GMAIL_SENDER
        email["To"] = formataddr((recipient_name, recipient_email))
        email.set_content(message)

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
            server.starttls()
            server.login(GMAIL_SENDER, GMAIL_APP_PASSWORD)
            server.send_message(email)

        print(f"Email sent to {recipient_name}: {recipient_email}")

        return {
            "status": "Email sent",
            "recipient": recipient_name,
            "email": recipient_email
        }

    except Exception as error:
        print(f"Email sending failed for {recipient_name}: {error}")

        return {
            "status": "Failed",
            "recipient": recipient_name,
            "reason": str(error)
        }


def notify_fire_emergency(class_name, confidence, risk, location=None):

    if confidence < 0.80:
        return {
            "status": "Not triggered",
            "reason": "Fire confidence is below 80%"
        }

    event_key = "FIRE_EMERGENCY"

    with notification_lock:
        current_time = time.time()
        last_time = last_notification_times.get(event_key, 0)

        if current_time - last_time < NOTIFICATION_COOLDOWN:
            print("Fire notification skipped: cooldown active.")

            return {
                "status": "Cooldown",
                "reason": "A recent fire notification was already generated"
            }

    # Validate live browser coordinates.
    location_text = "Live location unavailable"
    maps_link = "Unavailable"

    if isinstance(location, dict):
        try:
            latitude = float(location["latitude"])
            longitude = float(location["longitude"])

            if -90 <= latitude <= 90 and -180 <= longitude <= 180:
                location_text = (
                    f"Latitude: {latitude}\n"
                    f"Longitude: {longitude}"
                )
                maps_link = (
                    f"https://www.google.com/maps?q={latitude},{longitude}"
                )

        except (KeyError, TypeError, ValueError):
            pass

    common_message = (
        "FIRE EMERGENCY ALERT!\n\n"
        "Fire detected by the Intelligent Multi-Agent Fire Safety System.\n\n"
        f"Detection: {class_name}\n"
        f"Confidence: {confidence * 100:.2f}%\n"
        f"Risk Level: {risk}\n\n"
        "INCIDENT LOCATION:\n"
        f"{location_text}\n\n"
        f"Google Maps: {maps_link}\n\n"
        "Please verify the situation and follow emergency procedures.\n"
        
    )

    recipients = [
        ("Fire System Owner", OWNER_EMAIL),
        ("Nearest Fire Station", FIRE_STATION_EMAIL),
        ("Emergency Contact", EMERGENCY_CONTACT_EMAIL)
    ]

    results = []

    for recipient_name, recipient_email in recipients:

        result = send_gmail_alert(
            subject=f"FIRE EMERGENCY ALERT - {recipient_name}",
            message=common_message,
            recipient_name=recipient_name,
            recipient_email=recipient_email
        )

        results.append(result)

    successful_results = [
        result for result in results
        if result["status"] in ("Email sent", "Dry run")
    ]

    all_successful = len(successful_results) == len(recipients)

    # Avoid repeated attempts if at least one recipient was reached.
    if successful_results:
        with notification_lock:
            last_notification_times[event_key] = time.time()

    if all_successful:
        final_status = (
            "Dry run" if EMAIL_DRY_RUN else "Email sent"
        )
    elif successful_results:
        final_status = "Partially failed"
    else:
        final_status = "Failed"

    return {
        "status": final_status,
        "emails": results,
        "location": location_text,
        "maps_link": maps_link
    }
