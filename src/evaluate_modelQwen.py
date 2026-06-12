import os
import json
import glob
from openai import OpenAI
from IPython.display import Image
import base64
from PIL import Image
import io

# -------------------- CONFIG -------------------------


MODEL = "Qwen/Qwen3.5-9B"


# -----------------------------------------------------

def encode_image(image_path):
    """
    Opens an image and encodes it to base64 without resizing.
    Returns the encoded string.
    """
    with Image.open(image_path) as img:
        # Ensure the image is in RGB format (to avoid issues with alpha channels)
        img = img.convert("RGB")

        # Save the image into a memory buffer
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")

        # Encode the image buffer to base64
        encoded_image = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return encoded_image

def make_chat_completion(client, messages, question, encoded_fig, figure_file, session):
    current_user_content = [{"type": "text", "text": f"{question}"}]

    if encoded_fig:
        current_user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded_fig}"}
        })

    # Create the temporary payload for the model
    # (The model sees the image for this specific turn)
    request_messages = messages + [{"role": "user", "content": current_user_content}]

   # messages=[{"role": "user", "content": "hello"}],

    print("Evaluating...")
    response = client.chat.completions.create(
        model=MODEL,
        messages=request_messages,
        max_tokens=3520,
        temperature=1.0,
        top_p=0.95,
        presence_penalty=1.5,

    )

    # Now decide what to keep PERMANENTLY in history
    history_content = [{"type": "text", "text": f"{question}"}]

    # Only save image to history if this specific filename hasn't been saved yet
    if figure_file and figure_file not in session.seen_images:
        history_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded_fig}"}
        })
        session.seen_images.add(figure_file)

    messages.append({"role": "user", "content": history_content})
    messages.append({"role": "assistant", "content": response.choices[0].message.content})
    
    output = response.choices[0].message.content

    return response

def evaluate_modelQwen(question, figure_file, figure_dir, session):
    client = OpenAI(
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY")

    if figure_file:
        file_path = os.path.join(figure_dir, figure_file)
        if os.path.exists(file_path):
            encoded_fig = encode_image(file_path)
        else:
            print(f"File not found: {file_path}")
            encoded_fig = None
    else:
        encoded_fig = None

    # Pass everything including the figure_file name to track it
    response = make_chat_completion(
        client,
        session.messages,
        question,
        encoded_fig,
        figure_file,
        session
    )

    content_str = response.choices[0].message.content

    try:
        if content_str is None:
            return ""
    
        content = json.loads(content_str)
        answer = content.get("answer", "")
    
        if answer is None:
            answer = ""
    
        if isinstance(answer, list):
            answer = " ".join(map(str, answer))
        elif isinstance(answer, dict):
            answer = json.dumps(answer)
    
        answer = str(answer).strip()
    
    except Exception:
        answer = str(content_str or "").strip()
    
    return answer
    

    

