# gradio_app.py

import gradio as gr
from query_data import get_answer_from_query

# Optional: Disclaimer / intro text
INTRO_TEXT = """
### 🧠 Talk with DEEP Documents

**Disclaimer:** Doc AI is under development. Currently, you can only query:
1. Document 1 --
2. Document 2 --   
3. Document 3 --
"""

# Query handling function
def answer_question(query_text):
    if not query_text.strip():
        return "⚠️ Please enter a valid question."
    
    # Clean the input
    query_text = query_text.replace('?', '').replace('#', '').replace('!', '').replace('"', '')

    # Query the RAG system
    response = get_answer_from_query(query_text)

    # Format result for display
    answer = f"### 📌 Answer:\n{response['answer']}\n\n"
    sources = "\n".join(
        [f"- `{src['filename']}` (page {src['page']})" for src in response['sources']]
    )

    return f"{answer}### 📚 Sources:\n{sources}"


# Define Gradio UI
demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(lines=2, placeholder="Enter your question about DEEP documents..."),
    outputs=gr.Markdown(),
    title="🔍 DEEP Doc Chat",
    description=INTRO_TEXT,
    allow_flagging="never"
)

if __name__ == "__main__":
    demo.launch()


