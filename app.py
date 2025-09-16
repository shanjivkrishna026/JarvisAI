from dotenv import load_dotenv
import os
import google.generativeai as genai
import gradio as gr
import datetime

# ========================================
# 🔹 Load Environment Variables
# ========================================
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("❌ GEMINI_API_KEY missing. Add it to your .env file!")

# Configure Gemini API
genai.configure(api_key=api_key)

# ========================================
# 🔹 Load Context for RAG
# ========================================
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "ai_ml_course_prospectus.txt")

try:
    with open(file_path, "r", encoding="utf-8") as file:
        text_lines = file.readlines()
        text_context = "\n".join(line.strip() for line in text_lines if line.strip())
except Exception:
    text_context = "⚠️ Error extracting text from file..."

# =============================================
# 🔹 Gemini Response Function
# =============================================
def respond_stream(message, history, model_choice, use_rag):
    if history is None:
        history = []

    # System instruction
    if use_rag:
        system_prompt = (
            f"You are Jarvis AI, an assistant built by Prince Theodore.\n"
            f"Use the following AI/ML Course Context to answer:\n\n{text_context}"
        )
    else:
        system_prompt = (
            "You are an AI Motivational Speaker built by Prince Theodore. "
            "Engage the user with inspiring, encouraging, and thoughtful responses."
        )

    try:
        model = genai.GenerativeModel(
            model_name=model_choice,
            system_instruction=system_prompt
        )

        # Convert history to Gemini format
        gemini_history = []
        for msg in history:
            gemini_history.append({
                "role": msg["role"],
                "parts": [msg["content"]]
            })

        chat = model.start_chat(history=gemini_history)

        response_text = ""
        for chunk in chat.send_message(message, stream=True):
            response_text += chunk.text

            # Update Gradio in real-time
            new_history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": response_text}
            ]
            analytics = f"📝 Words: {len(response_text.split())} | 🕒 {datetime.datetime.now().strftime('%H:%M:%S')}"
            yield new_history, analytics

    except Exception as e:
        error_msg = f"❌ Error: {e}"
        yield history + [{"role": "assistant", "content": error_msg}], f"⚠️ Error at {datetime.datetime.now().strftime('%H:%M:%S')}"

# ========================================
# 🔹 Save Chat Function
# ========================================
def save_chat(history):
    filename = f"chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        for msg in history:
            f.write(f"{msg['role'].capitalize()}: {msg['content']}\n\n")
    return f"✅ Chat saved as {filename}"

# ========================================
# 🔹 Theme Toggle
# ========================================
def toggle_theme(current_theme):
    return "dark" if current_theme == "light" else "light"

# ========================================
# 🔹 Custom CSS
# ========================================
custom_css = """
/* Default Light Theme */
#chatbot_box {
    background-color: #ffffff !important;
    color: #000000 !important;
}
/* Dark Theme */
.dark #chatbot_box {
    background-color: #1e1e1e !important;
    color: #ffffff !important;
}
"""

# ========================================
# 🔹 Build Gradio UI
# ========================================
with gr.Blocks(css=custom_css) as demo:
    gr.Markdown("<h1 align='center'>🤖 Jarvis AI - Motivational + RAG Chatbot</h1>")

    theme_state = gr.State("light")  # Default theme = light

    with gr.Row():
        use_rag = gr.Checkbox(label="Enable RAG Mode (Use AI/ML Course Context)", value=False)
        model_choice = gr.Dropdown(
            ["gemini-1.5-flash", "gemini-1.5-pro"],
            label="Choose Model",
            value="gemini-1.5-flash"
        )

    chatbot = gr.Chatbot(
        label="Jarvis",
        type="messages",   # ✅ FIXED: required new format
        height=420,
        elem_id="chatbot_box"
    )

    txt = gr.Textbox(placeholder="Type your message here...")

    with gr.Row():
        clear = gr.Button("🧹 Clear Chat")
        save = gr.Button("💾 Save Chat")
        theme_toggle = gr.Button("🌗 Toggle Theme")

    analytics = gr.Textbox(label="Conversation Analytics")

    # Submit logic ✅ FIXED: removed None inputs
    txt.submit(
        respond_stream,
        inputs=[txt, chatbot, model_choice, use_rag],
        outputs=[chatbot, analytics]
    )
    clear.click(lambda: [], None, chatbot)
    save.click(save_chat, chatbot, None)

    # Theme toggle
    theme_toggle.click(
        toggle_theme,
        theme_state,
        theme_state,
        js="(theme) => { document.body.classList.toggle('dark'); return theme }"
    )

# ========================================
# 🔹 Launch App
# ========================================
if __name__ == "__main__":
    demo.launch(debug=True)