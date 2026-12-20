import requests
import json
import os


def main():
    url = "https://aip.baidubce.com/oauth/2.0/token"
    params = {
        "client_id": os.environ["BAIDU_OCR_API_KEY"],
        "client_secret": os.environ["BAIDU_OCR_SECRET_KEY"],
        "grant_type": "client_credentials",
    }

    payload = json.dumps("", ensure_ascii=False)
    headers = {
        'Content-Type': 'application/json',
        'Accept': 'application/json'
    }

    try:
        response = requests.request(
            "POST", url, params=params, headers=headers, data=payload.encode("utf-8"), timeout=15
        )
        response.raise_for_status()
        if response.json().get("access_token"):
            print("Access Token 获取成功")
            return
    except (requests.RequestException, ValueError):
        pass
    raise SystemExit("Access Token 获取失败")


if __name__ == '__main__':
    main()
