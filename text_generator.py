import os
import json
from groq import Groq
from django.conf import settings

def generate_dyslexia_test_sentence():
    """Generate a random sentence for dyslexia testing using Groq API"""
    
    # Get API key from environment or Django settings
    api_key = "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"
    
    client = Groq(api_key=api_key)
    
    try:
        completion = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": "give a random small sentence to test dyslexia, just the sentence only no other text on the result om this prompt"
                }
            ],
            temperature=0.8,
            max_tokens=50,
            top_p=1,
            stream=False,
            stop=None
        )
        
        # Extract and clean the sentence
        sentence = completion.choices[0].message.content.strip()
        
        # Remove quotes if present
        sentence = sentence.replace('"', '').replace("'", "")
        
        # Ensure it ends with a period
        if not sentence.endswith('.'):
            sentence = sentence + '.'
            
        # Capitalize first letter
        sentence = sentence[0].upper() + sentence[1:] if sentence else ""
        
        return sentence
        
    except Exception as e:
        # Fallback sentences if API fails
        fallback_sentences = [
            "The quick brown fox jumps over the lazy dog.",
            "Birds fly high in the clear blue sky.",
            "Children play games in the sunny park.",
            "She reads books under the tall oak tree.",
            "Waves crash loudly on the sandy beach."
        ]
        import random
        return random.choice(fallback_sentences)

# Test the function
if __name__ == "__main__":
    sentence = generate_dyslexia_test_sentence()
    print(f"Generated sentence: {sentence}")