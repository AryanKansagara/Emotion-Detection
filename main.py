import cv2 as cv 
from deepface import DeepFace
img = cv.imread('happyboy.jpg')
import matplotlib.pyplot as plt

plt.imshow(cv.cvtColor(img,cv.COLOR_BGR2RGB))

predictions = DeepFace.analyze(img)
print(predictions)