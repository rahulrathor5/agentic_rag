from app.core.config import get_settings

setting=get_settings()

print(f"app name:{setting.groq_model}")
print(f"app environments:{setting.groq_api_key }")