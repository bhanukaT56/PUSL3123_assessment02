"""Live facial expression recognition. Press q to quit, s to save a screenshot."""
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms

from model_deeper import DeeperCNN

HERE = Path(__file__).parent
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Same preprocessing as training
preprocess = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def main():
    model = DeeperCNN()
    model.load_state_dict(torch.load(HERE / "combined.pth", map_location="cpu"))
    model.eval()

    face_finder = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open the webcam. Close other apps using it.")
        return

    last_time, shots = time.time(), 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the webcam.")
                break

            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_finder.detectMultiScale(
                grey, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

            for (x, y, w, h) in faces:
                face = Image.fromarray(grey[y:y + h, x:x + w])
                with torch.no_grad():
                    chances = torch.softmax(model(preprocess(face).unsqueeze(0)), 1)[0]
                best = int(chances.argmax())
                text = f"{CLASSES[best]} {chances[best].item():.0%}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, text, (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            now = time.time()
            fps, last_time = 1 / max(now - last_time, 1e-6), now
            cv2.putText(frame, f"FPS: {fps:.0f}", (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("Expression recognition (q quit, s save)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                shots += 1
                cv2.imwrite(str(HERE / f"screenshot_{shots}.png"), frame)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()