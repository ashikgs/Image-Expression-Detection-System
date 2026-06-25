# image_expression_detection.py

from deepface import DeepFace
import cv2

def main():
    # Path to your image
    image_path = "face.jpg"  # Replace with your image file path

    # Load image
    img = cv2.imread(image_path)

    if img is None:
        print(f"Error: Could not load image '{image_path}'.")
        return

    try:
        # Analyze facial expression
        result = DeepFace.analyze(img, actions=["emotion"], enforce_detection=False)

        # DeepFace may return a list if multiple faces detected
        if isinstance(result, list):
            result = result[0]

        # Extract dominant emotion and all emotion probabilities
        emotion = result.get("dominant_emotion", "Unknown")
        emotions = result.get("emotion", {})

        # Draw dominant emotion text on image
        cv2.putText(img,
                    f"Dominant Emotion: {emotion}",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA)

        # Draw all emotions with probabilities
        y0, dy = 80, 25
        for i, (emo, score) in enumerate(emotions.items()):
            text = f"{emo}: {score:.2f}%"
            y = y0 + i * dy
            cv2.putText(img, text, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Show the image
        cv2.imshow("Facial Expression Detection", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as e:
        print("Error detecting face:", e)


if __name__ == "__main__":
    main()
