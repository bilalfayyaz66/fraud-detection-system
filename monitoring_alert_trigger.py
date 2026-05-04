import requests
import os


GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_OWNER = os.getenv("GITHUB_OWNER", "bilalfayyaz66")
GITHUB_REPO = os.getenv("GITHUB_REPO", "fraud-detection-system")


def trigger_retraining(reason: str):
    url = f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/dispatches"

    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {GITHUB_TOKEN}"
    }

    payload = {
        "event_type": "model_monitoring_alert",
        "client_payload": {
            "reason": reason
        }
    }

    response = requests.post(url, headers=headers, json=payload)

    print("Status code:", response.status_code)

    if response.status_code == 204:
        print("CI/CD retraining trigger sent successfully.")
    else:
        print("Failed to trigger CI/CD.")
        print(response.text)


if __name__ == "__main__":
    trigger_retraining("Fraud recall dropped below threshold or data drift exceeded limit.")