import os
import ollama
from typing import List
from dotenv import load_dotenv

load_dotenv()

# ollama configuration
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "OussamaELALLAM/MedExpert")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


# configure ollama client
ollama_host = os.getenv('OLLAMA_HOST', 'localhost:11434')
client = ollama.Client(host=ollama_host)


def generate_answer(prompt: str, max_length: int = 512) -> str:
    try:
        response = client.generate(
            model=OLLAMA_MODEL,
            prompt=prompt,
            options={
                'temperature': 0.1, 
                'top_p': 0.9,          
                'top_k': 40,           
                'num_predict': max_length,  
            }
        )
        
        return response['response'].strip()
    
    except Exception as e:
        print(f"Error in generate_answer: {str(e)}")
        # fallback response
        return "I apologize, but I'm experiencing technical difficulties. Please try again or consult a healthcare professional for urgent matters."



def build_prompt(query: str, retrieved: List[dict], chat_history: List[List[str]] = None) -> str:
    """Construct a prompt combining retrieved passages and user query for medical context."""
    context_texts = []
    for r in retrieved:
        text = r.get("text") or r.get("metadata", {}).get("text", "")
        src = r.get("metadata", {}).get("filename", "unknown")
        # Limit text length to avoid overly long prompts
        if len(text) > 1000:
            text = text[:1000] + "..."

        context_texts.append(f"SOURCE: {src}\nCONTENT: {text}\n---\n")
    history_text = ""
    if chat_history:
        for turn in chat_history[-4:]:  # Keep last 4 exchanges
            if len(turn) >= 2:
                history_text += f"USER: {turn[0]}\nASSISTANT: {turn[1]}\n"

    prompt = (
        "You are MedExpert, a specialized medical assistant. Your role is to answer the query STRICTLY in one sentence based on provide accurate, "
        "medical information. DO NOT GENERATE ANY NOTE OR WARNINGS.\n\n"
        
        "MEDICAL CONTEXT DOCUMENTS:\n"
        f"{''.join(context_texts)}\n\n"
        
        "USER'S CURRENT QUESTION:\n"
        f"{query}\n\n"
    
    )
    return prompt