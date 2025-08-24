from flask import Flask, request, jsonify, Response
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from threading import Thread
import time

# --- Step 1: Initialize Flask App ---
app = Flask(__name__)

# --- Step 2: Load the tokenizer and model ---
# Make sure this path points to where you saved the model
local_model_path = "./LFM2-350M-local"

print(f"Loading tokenizer from: {local_model_path}")
tokenizer = AutoTokenizer.from_pretrained(local_model_path)

print(f"Loading model from: {local_model_path}")
model = AutoModelForCausalLM.from_pretrained(local_model_path)

# --- Step 3: Base streaming function (unchanged) ---
def stream_chat(messages, tokenizer, model, max_new_tokens=35000):
    """
    A generator function that yields tokens for streaming.
    """
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        streamer=streamer,
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for token in streamer:
        yield token

# --- Step 4: New generator for the two-stage thinking process ---
def stream_thinking_and_answer(user_input, tokenizer, model):
    """
    A generator that first streams the thinking process, then streams the final answer.
    """
    # === Stage 1: Thinking ===
    yield "--- Thinking ---\n"
    
    stage1_prompt = [
        {"role": "user", "content": f"""
Think deeply about the following question. Write out your step-by-step reasoning.
Do NOT give the final answer yet, only your detailed thoughts.

Question: {user_input}
"""}
    ]

    thinking_result = ""
    # Stream and capture the thinking process
    for token in stream_chat(stage1_prompt, tokenizer, model):
        thinking_result += token
        yield token
    

    # === Stage 2: Reasoning to Answer ===
    yield "\n\n--- Final Answer ---\n"

    stage2_prompt = [
        {"role": "user", "content": f"""
Based on the following reasoning, provide the final clear answer.

Reasoning:
{thinking_result}

Final Answer:
"""}
    ]

    # Stream the final answer
    for token in stream_chat(stage2_prompt, tokenizer, model):
        yield token


# --- Step 5: Define the API routes ---

@app.route('/normal', methods=['POST'])
def normal_response():
    """
    Endpoint for a direct, streaming response.
    Expects JSON with a 'message' key.
    """
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({"error": "Request must be JSON and contain a 'message' key."}), 400

    user_message = data['message']
    messages = [{"role": "user", "content": user_message}]

    # Return a streaming response
    return Response(stream_chat(messages, tokenizer, model), mimetype='text/plain')

@app.route('/thinking', methods=['POST'])
def thinking_response():
    """
    Endpoint that streams the thinking process and then the final answer.
    """
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({"error": "Request must be JSON and contain a 'message' key."}), 400

    user_input = data['message']

    # Use the new generator to stream both parts
    return Response(stream_thinking_and_answer(user_input, tokenizer, model), mimetype='text/plain')


# --- Step 6: Run the Flask App ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)