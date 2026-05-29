from groq import Groq

client = Groq(api_key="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")
completion = client.chat.completions.create(
    model="meta-llama/llama-4-scout-17b-16e-instruct",
    messages=[
      {
        "role": "user",
        "content": "give a random small sentence to test dyslexia, just the sentence only no other text on the result om this prompt accorlding to the current time"
      }
    ],
    temperature=1,
    max_completion_tokens=1024,
    top_p=1,
    stream=True,
    stop=None
)

for chunk in completion:
    print(chunk.choices[0].delta.content or "", end="")
