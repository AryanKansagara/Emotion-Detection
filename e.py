import cv2
import numpy as np
from keras.models import load_model

# Load the trained model
model = load_model('emotion_detection.h5')

# Create a list of emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Initialize the camera
cap = cv2.VideoCapture(0)

while True:
    # Read the frame from the camera
    ret, frame = cap.read()

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize the frame to 48x48 pixels
    resized = cv2.resize(gray, (48, 48), interpolation = cv2.INTER_AREA)

    # Reshape the frame to a 4D tensor with shape (1, 48, 48, 1)
    tensor = np.reshape(resized, (1, 48, 48, 1))

    # Normalize the tensor
    tensor = tensor / 255.0

    # Predict the emotion using the trained model
    predictions = model.predict(tensor)

    # Get the index of the maximum value in the predictions
    index = np.argmax(predictions)

    # Get the corresponding emotion label
    emotion = emotion_labels[index]

    # Draw the emotion label on the frame
    cv2.putText(frame, emotion, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show the frame
    cv2.imshow('Live Emotion Detection', frame)

    # Check for key presses
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and destroy all windows
cap.release()
cv2.destroyAllWindows()
