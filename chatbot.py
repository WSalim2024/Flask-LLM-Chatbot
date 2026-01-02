from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# 1. Configuration
# Using a distilled model for speed and efficiency
model_name = "facebook/blenderbot-400M-distill"


def run_chatbot():
    # 2. Initialization
    print(f"--- System: Loading model '{model_name}' ---")
    try:
        # Load model and tokenizer
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("--- System: Brain Online. Type 'exit' to quit. ---")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 3. Conversation Memory
    # We use a list to keep track of the back-and-forth
    conversation_history = []

    # 4. The Interaction Loop
    while True:
        try:
            # Fetch user input
            user_input = input("\nYou > ")

            # Exit strategy
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("Bot: Goodbye! Have a productive day.")
                break

            # CONTEXT MANAGEMENT (The Fix for your IndexError)
            # We only take the last 6 entries (3 turns) to stay within the 128-token limit
            history_string = "\n".join(conversation_history[-6:])

            # TOKENIZATION
            # truncation=True and max_length=128 ensures we never crash the buffer
            inputs = tokenizer.encode_plus(
                history_string,
                user_input,
                return_tensors="pt",
                truncation=True,
                max_length=128
            )

            # GENERATION
            # The model processes the tensors and generates a response
            outputs = model.generate(**inputs)

            # DECODING
            # Convert those numbers back into human-readable text
            response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

            print(f"Bot > {response}")

            # UPDATE HISTORY
            conversation_history.append(user_input)
            conversation_history.append(response)

        except KeyboardInterrupt:
            print("\n--- System: Interrupted by user. Shutting down. ---")
            break
        except Exception as e:
            print(f"--- System Error: {e} ---")


if __name__ == "__main__":
    run_chatbot()