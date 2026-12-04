
import cv2
import ollama

# 1. Capture one image from your webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

success, frame = camera.read()
camera.release()

if not success:
    print("Error: Could not capture an image.")
    exit()

# 2. Save the captured image
image_path = "vlm_test.jpg"
cv2.imwrite(image_path, frame)

print("Image captured! Sending it to the VLM...")

# 3. Send the actual image and question to Qwen
response = ollama.chat(
    model="qwen2.5vl:3b",
    messages=[
        {
            "role": "user",
            "content": (
                "Describe the scene you can actually see. "
                "Identify visible objects and where they are located. "
                "Do not guess if something is unclear."
            ),
            "images": [image_path],
        }
    ],
)

# 4. Display the answer
print("\nVLM Observation:")
print(response["message"]["content"])

