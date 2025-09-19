import os
import time
import cv2
from pyzbar.pyzbar import decode

def process_image(image_path):
    """Read and decode QR codes from image, and annotate image with decoded text."""
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    start_time = time.time()
    decoded_objects = decode(image_rgb)
    end_time = time.time()
    inference_time = end_time - start_time

    detected = True
    if len(decoded_objects) == 0:
        detected = False
        return detected,image,inference_time

    # Annotate image with decoded text
    y_offset = 100 # Starting y-coordinate for text display
    for obj in decoded_objects:
        if obj.type == 'QRCODE':
            text = obj.data.decode('utf-8')
            # Draw rectangle around QR code
            (x, y, w, h) = obj.rect
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Put text with vertical spacing
            cv2.putText(image, text, (x, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                        2, (255, 0, 0), 2, cv2.LINE_AA)
            y_offset += 30  # Increase vertical offset for next text

    return detected,image, inference_time

def main():
    folder_path = 'MSIL_Conveyor'
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')
    image_files = sorted(
        [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
    )
    inference_times = []

    for filename in image_files:
        image_path = os.path.join(folder_path, filename)
        detected,annotated_image, time_taken = process_image(image_path)
        inference_times.append(time_taken)

        # Optional: Show or save the image
        # cv2.imshow('Annotated Image', annotated_image)
        # cv2.waitKey(0)

        # Save annotated image (optional)
        if detected:
            output_path = os.path.join('output_detected', filename)
            os.makedirs('output_detected', exist_ok=True)
            cv2.imwrite(output_path, annotated_image)
        else:
            output_path = os.path.join('output_not_detected', filename)
            os.makedirs('output_not_detected', exist_ok=True)
            cv2.imwrite(output_path, annotated_image)


    # Summary
    print("Average Inference Time:", sum(inference_times) / len(inference_times))

if __name__ == "__main__":
    main()
