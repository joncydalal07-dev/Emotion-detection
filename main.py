import cv2
from fer import FER
from textblob import TextBlob
import speech_recognition as sr


def detect_text_emotion():
    text = input("Enter a sentence: ")
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        emotion = "Happy"
    elif polarity < 0:
        emotion = "Sad"
    else:
        emotion = "Neutral"

    print("Text Emotion:", emotion)
    return emotion


def detect_face_emotion():
    print("\nOpening camera... Press Q to exit")

    detector = FER()
    cap = cv2.VideoCapture(0)

    face_emotion = "Neutral"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.detect_emotions(frame)

        if result:
            emotions = result[0]["emotions"]
            face_emotion = max(emotions, key=emotions.get)

            cv2.putText(frame, face_emotion,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)

        cv2.imshow("Face Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("Face Emotion:", face_emotion)
    return face_emotion


def detect_voice_emotion():
    recognizer = sr.Recognizer()

    print("\nSpeak something...")

    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

        try:
            text = recognizer.recognize_google(audio)
            print("You said:", text)

            polarity = TextBlob(text).sentiment.polarity

            if polarity > 0:
                emotion = "Happy"
            elif polarity < 0:
                emotion = "Sad"
            else:
                emotion = "Neutral"

        except:
            print("Could not understand audio")
            emotion = "Neutral"

    print("Voice Emotion:", emotion)
    return emotion


def final_emotion(text, face, voice):
    emotions = [text, face, voice]
    return max(set(emotions), key=emotions.count)


print("===== Emotion Detection System =====")

text_emotion = detect_text_emotion()
face_emotion = detect_face_emotion()
voice_emotion = detect_voice_emotion()
final = final_emotion(text_emotion, face_emotion, voice_emotion)

print("\nFINAL EMOTION:", final)