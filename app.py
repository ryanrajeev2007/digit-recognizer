import numpy as np
import torch
import gradio as gr
from PIL import Image, ImageOps
from torchvision import transforms
from model import DigitCNN

# 1. Load the trained model weights
device = torch.device("cpu")
model = DigitCNN().to(device)
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model.eval()

# Same normalization stats used during training
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

def predict_digit(sketch):
    if sketch is None:
        return {}

    # Extract composite image array from Gradio Sketchpad dictionary
    img_array = sketch["composite"] if isinstance(sketch, dict) else sketch

    # Convert to grayscale PIL Image
    pil_img = Image.fromarray(img_array.astype("uint8")).convert("L")

    # Invert colors if drawn on a light background so ink is white & background is black
    if np.array(pil_img).mean() > 127:
        pil_img = ImageOps.invert(pil_img)

    # Shrink drawing down to 28x28 grid and convert to normalized tensor
    pil_img = pil_img.resize((28, 28), Image.Resampling.LANCZOS)
    tensor = transform(pil_img).unsqueeze(0).to(device)  # Shape: (1, 1, 28, 28)

    # Predict probabilities for digits 0-9
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    return {str(i): float(probs[i]) for i in range(10)}

# 2. Launch the Interactive Web Canvas
demo = gr.Interface(
    fn=predict_digit,
    inputs=gr.Sketchpad(type="numpy", image_mode="L", canvas_size=(280, 280), label="Draw a Digit (0-9)"),
    outputs=gr.Label(num_top_classes=3, label="Robot's Top Guesses"),
    title="Handwritten Digit Recognizer",
    description="Draw a single digit from 0 to 9 in the box and click Submit to see what the CNN predicts.",
    live=True
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)