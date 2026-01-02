from flask import Flask, request, render_template
from flask_cors import CORS
import json
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

app = Flask(__name__)
CORS(app)

# --- Configuration: The Upgraded Brain ---
# google/flan-t5-large follows instructions much better than Blenderbot
model_name = "google/flan-t5-large"

print(f"--- System: Loading {model_name}... ---")
# AutoModelForSeq2SeqLM is the standard class for these types of models
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Using a list to store conversation history
conversation_history = []


@app.route('/', methods=['GET'])
def home():
    """Serves the front-end index.html file"""
    return render_template('index.html')


@app.route('/chatbot', methods=['POST'])
def handle_prompt():
    """Handles the chatbot logic"""
    try:
        # Read the incoming prompt from the web page
        data = json.loads(request.get_data(as_text=True))
        user_input = data.get('prompt', "").strip()

        if not user_input:
            return "I'm ready when you are. What should we talk about?"

        # 1. System Instruction (Setting the Tone)
        # This gives the model a 'persona' from turn one
        system_instruction = "You are a professional AI assistant. Provide clear, direct, and varied answers."

        # 2. Context Management
        # We limit history to keep the total prompt under the token limit
        history_string = "\n".join(conversation_history[-4:])
        full_prompt = f"{system_instruction}\n{history_string}\nUser: {user_input}\nAssistant:"

        # 3. Tokenization (Turning text into data the model understands)
        inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=512)

        # 4. Refined Generation Parameters (Anti-Stutter Logic)
        # no_repeat_ngram_size stops the 'hi hi hi' loops
        outputs = model.generate(
            **inputs,
            max_length=100,
            no_repeat_ngram_size=3,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )

        # 5. Decoding (Turning data back into text)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        # 6. Update History
        conversation_history.append(f"User: {user_input}")
        conversation_history.append(f"Assistant: {response}")

        return response

    except Exception as e:
        print(f"Operational Error: {e}")
        return "I had a momentary lapse in focus. Could you try that again?"


if __name__ == '__main__':
    # Start the Flask server
    app.run(port=5000, debug=True)