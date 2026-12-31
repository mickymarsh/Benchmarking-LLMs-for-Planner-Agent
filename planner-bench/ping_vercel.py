from dotenv import load_dotenv
import litellm

load_dotenv()

models = [
    "vercel_ai_gateway/zai/glm-5.3-flash",
]

for m in models:
    try:
        r = litellm.completion(
            model=m,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=512,
            timeout=60,
        )
        msg = r.choices[0].message
        print(f"{m} -> OK | content={repr(msg.content)} | finish={r.choices[0].finish_reason}")
    except Exception as e:
        print(f"{m} -> FAIL | {type(e).__name__}: {str(e)[:140]}")