
import ollama

response = ollama.generate(
    model="ministral-3:8b",
    prompt="Why does the moon glow?"
)

print(response["response"])
