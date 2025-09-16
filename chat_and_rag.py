from dotenv import load_dotenv
import os
import google.generativeai as genai

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("Error: GEMINI_API_KEY not found in .env file")
    exit(1)

# Configure Gemini API
genai.configure(api_key=api_key)

# Safely build the file path
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "ai_ml_course_prospectus.txt")

# Load text context from file
try:
    with open(file_path, "r", encoding="utf-8") as file:
        text_lines = file.readlines()
        text_context = "\n".join(
            line.strip() for line in text_lines if line.strip()
        )
    print("Context loaded successfully:", text_context[:200], "...")
except Exception as e:
    print(f"Error reading the text file: {e}")
    text_context = "Error extracting text from text file"


def get_response(message: str, history: list, use_rag: bool = False) -> str:
    """
    Chatbot that supports both memory + optional RAG.
    - message: current user input
    - history: list of {"role": "...", "content": "..."} messages
    - use_rag: if True, include RAG context in system prompt
    """
    print(f"\nProcessing message: {message} | RAG: {use_rag}")

    if use_rag:
        system_prompt = (
            f"You are Jarvis AI, an assistant built by Prince Theodore.\n"
            f"Use the following context to answer user queries:\n\n{text_context}"
        )
    else:
        system_prompt = (
            "You are an AI Motivational Speaker built by Prince Theodore. "
            "Engage the user with inspiring, encouraging, and thoughtful responses."
        )

    try:
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=system_prompt
        )

        # Convert history to Gemini format
        gemini_history = []
        for msg in history:
            if msg["role"] == "user":
                gemini_history.append({"role": "user", "parts": [msg["content"]]})
            elif msg["role"] in ["assistant", "model"]:  # normalize assistant role
                gemini_history.append({"role": "model", "parts": [msg["content"]]})

        # Start chat with history
        chat = model.start_chat(history=gemini_history)

        # Send the new message
        response = chat.send_message(message)
        ai_response = getattr(response, "text", str(response))  # safer handling
        print(f"API response: {ai_response[:200]} ...")
        return ai_response

    except Exception as e:
        print(f"Error in get_response: {e}")
        return f"Sorry, I encountered an error: {str(e)}"


if __name__ == "__main__":
    history = []

    # Normal chatbot mode
    user_msg = "Give me a motivational quote about perseverance."
    reply = get_response(user_msg, history, use_rag=False)
    print("\nMotivational Bot:", reply)
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": reply})

    # RAG mode
    user_msg = "Tell me about Machine Learning Basics"
    reply = get_response(user_msg, history, use_rag=True)
    print("\nRAG Bot:", reply)
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": reply})