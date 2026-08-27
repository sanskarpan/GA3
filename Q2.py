import os

import httpx


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY must be set before running Q2.py")

def count_tokens():
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "List only the valid English words from these: cp, T6CHzFKtg2, AnXPlgtk, D3w7W0, DLiE5, 0Ev6iU, 4a3r91sSS, WrfwxjR, g0, 8AHQ1XaEUZ, Hq3RQ1dp, aVNY, Rcc, x1Is3wlB, c, HbO2hZvp, 7ciaj902o, dAuUTxD0, Q3, 8JqS, 9CpfGz, ScfP, ItzDn, Jhh8, 8UtAI0LP, by, fPbA5sD, 77OG8wqxga, 0Lg, Y4EU94, pGP3, St4R, zrib, HktufRRml2, ChT, NOGIucO, TL1NXCjh, M, BNM0d6uhzL, 5pYVv, uS0G, GbCwVTR, RDZ7K5, 9pAjeA0n, zGwB6ZLtPg, dD, 5zNs, UxbCE7UhVo"}
        ],
        "logprobs": True,  # Helps retrieve token count
        "max_tokens": 1  # Prevents unnecessary output
    }
    
    response = httpx.post(url, json=data, headers=headers, timeout=30)

    response.raise_for_status()
    
    result = response.json()
    token_count = result["usage"]["prompt_tokens"]  # Extracts token count from response

    print(f"Total input tokens: {token_count}")

count_tokens()
