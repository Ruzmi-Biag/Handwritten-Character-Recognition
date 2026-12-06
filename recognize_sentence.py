
import os
import cv2
import torch
import numpy as np

from PIL import Image, ImageDraw, ImageFont
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# --------------------------------
# 1. FILE PATHS
# --------------------------------

IMAGE_PATH = "input/handwriting.jpg"
OUTPUT_PATH = "output/recognized_text.txt"

# --------------------------------
# 2. CHECK INPUT IMAGE
# --------------------------------

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(
        "Please place handwriting.jpg inside the input folder."
    )

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise ValueError("Unable to read the input image.")

print("Image loaded successfully!")

# --------------------------------
# 3. DETECT HANDWRITTEN LINES
# --------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Identify dark handwriting
binary = (gray < 200).astype(np.uint8)

# Count dark pixels in each row
horizontal_projection = np.sum(binary, axis=1)

# Find rows containing handwriting
active_rows = np.where(horizontal_projection > 2)[0]

if len(active_rows) == 0:
    raise ValueError("No handwriting detected in the image.")

# Group consecutive active rows
line_regions = []

start = previous = active_rows[0]

for row in active_rows[1:]:
    if row > previous + 1:
        line_regions.append((start, previous))
        start = row

    previous = row

line_regions.append((start, previous))

print("Detected handwritten lines:", len(line_regions))

# --------------------------------
# 4. LOAD TROCR MODEL
# --------------------------------

print("Loading TrOCR model...")

model_name = "microsoft/trocr-base-handwritten"

processor = TrOCRProcessor.from_pretrained(model_name)

model = VisionEncoderDecoderModel.from_pretrained(model_name)

device = torch.device("cpu")
model.to(device)
model.eval()

# --------------------------------
# 5. RECOGNIZE EACH LINE
# --------------------------------

recognized_lines = []

for index, (y1, y2) in enumerate(line_regions):

    # Add padding around the line
    y1 = max(0, int(y1) - 12)
    y2 = min(image.shape[0], int(y2) + 13)

    line_image = image[y1:y2, :]

    # Find the horizontal boundaries of the handwriting
    line_gray = cv2.cvtColor(line_image, cv2.COLOR_BGR2GRAY)
    line_binary = line_gray < 200

    active_columns = np.where(np.sum(line_binary, axis=0) > 1)[0]

    if len(active_columns) == 0:
        continue

    x1 = max(0, int(active_columns[0]) - 12)
    x2 = min(image.shape[1], int(active_columns[-1]) + 13)

    line_image = line_image[:, x1:x2]

    # Convert OpenCV image to PIL RGB
    pil_image = Image.fromarray(
        cv2.cvtColor(line_image, cv2.COLOR_BGR2RGB)
    )

    # Prepare input for TrOCR
    pixel_values = processor(
        images=pil_image,
        return_tensors="pt"
    ).pixel_values.to(device)

    # Predict text
    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=128
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    recognized_lines.append(text)

    print(f"Line {index + 1}: {text}")

# --------------------------------
# 6. COMBINE RECOGNIZED LINES
# --------------------------------

final_text = "\n".join(recognized_lines)

print("\n========== FINAL RECOGNIZED TEXT ==========\n")
print(final_text)

# --------------------------------
# 7. SAVE TEXT FILE
# --------------------------------

os.makedirs("output", exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    file.write(final_text)

print("\n==========================================")
print("Recognition completed!")
print("Saved to:", OUTPUT_PATH)


# --------------------------------
# 8. GENERATE TEXT AS PNG IMAGE
# --------------------------------

print("Generating text image...")

# Image settings
image_width = 1400
margin = 80
font_size = 38
line_spacing = 20

# Create drawing canvas
font_path = "C:/Windows/Fonts/arial.ttf"

try:
    font = ImageFont.truetype(font_path, font_size)
    title_font = ImageFont.truetype(font_path, 48)
except OSError:
    font = ImageFont.load_default()
    title_font = font

# Temporary canvas for measuring text
temp_image = Image.new("RGB", (image_width, 100), "white")
draw = ImageDraw.Draw(temp_image)

# Wrap text according to image width
wrapped_lines = []

for paragraph in final_text.split("\n"):
    words = paragraph.split()
    current_line = ""

    for word in words:
        test_line = current_line + " " + word if current_line else word

        if draw.textlength(test_line, font=font) <= image_width - 2 * margin:
            current_line = test_line
        else:
            if current_line:
                wrapped_lines.append(current_line)
            current_line = word

    if current_line:
        wrapped_lines.append(current_line)

# Calculate image height
line_height = font_size + line_spacing
image_height = margin * 2 + 100 + len(wrapped_lines) * line_height

# Create final image
result_image = Image.new(
    "RGB",
    (image_width, image_height),
    "white"
)

draw = ImageDraw.Draw(result_image)

# Draw heading
draw.text(
    (margin, margin),
    "RECOGNIZED HANDWRITING",
    fill="black",
    font=title_font
)

# Draw recognized text
y_position = margin + 100

for line in wrapped_lines:
    draw.text(
        (margin, y_position),
        line,
        fill="black",
        font=font
    )
    y_position += line_height

# Save PNG
png_path = "output/recognized_text.png"

result_image.save(png_path)

print("PNG image generated successfully!")
print("Image location:", png_path)
