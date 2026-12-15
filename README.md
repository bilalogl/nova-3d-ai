# NOVA 3D AI
Render Python web service: build `pip install -r requirements.txt`; start `gunicorn --workers 1 --threads 4 --bind 0.0.0.0:$PORT app:app`.
Set BOT_TOKEN (renew exposed token), OWNER_CHAT_ID, WEBHOOK_SECRET, HF_TOKEN if required, HF_SPACE, HF_API_NAME and HF_ARGS_JSON (named parameters from the Space API, with "$IMAGE" as image placeholder). Register Telegram setWebhook with service URL + /webhook and secret_token. Hunyuan API schema and quota must be verified before use. Free Render may sleep or interrupt background jobs. No secrets in GitHub.
