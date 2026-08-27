import base64

# Path to the uploaded image
image_path = "download.png"

# Read and encode the image to base64
with open(image_path, "rb") as image_file:
    base64_encoded_image = base64.b64encode(image_file.read()).decode("utf-8")

# Output a shortened version of the base64 string
print(base64_encoded_image)