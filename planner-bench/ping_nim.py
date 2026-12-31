from dotenv import load_dotenv
import litellm

load_dotenv()

models = [
    "nvidia_nim/google/gemma-3-12b-it",
    "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia_nim/z-ai/glm-5.3-flash",
    "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b",
]

for m in models:
    try:
        r = litellm.completion(
            model=m,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=256,
            timeout=30,
        )
        msg = r.choices[0].message
        print(f"{m} -> OK | content={repr(msg.content)} | finish={r.choices[0].finish_reason}")
    except Exception as e:
        print(f"{m} -> FAIL | {type(e).__name__}: {str(e)[:120]}")